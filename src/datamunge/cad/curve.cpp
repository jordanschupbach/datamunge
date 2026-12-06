// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
#include <datamunge/cad/curve.hpp>

#include <datamunge/base/bridge.hpp>
#include "curve_impl.h"

#include <algorithm>
#include <bit>
#include <typeinfo>

namespace datamunge::cad {
namespace {

inline std::size_t Idx(int i) { return static_cast<std::size_t>(i); }

/// @brief Keeps callback state and reusable derivative storage for one numerical operation.
struct CurveEvaluation {
    const Curve3& curve;  ///< Original polymorphic curve.
    std::vector<Vec3d> derivatives{};  ///< Storage provided to virtual derivatives.
};

/// @brief Evaluates and checks the derivative vector supplied by a user curve.
void evaluate_derivatives(CurveEvaluation& state, double u, int order) {
    state.derivatives.clear();
    state.curve.Derivatives(u, order, &state.derivatives);
    if (state.derivatives.size() <= Idx(order))
        throw std::logic_error("CAD curve returned too few derivatives");
}

/// @brief Calls the legacy virtual evaluator without letting exceptions cross C frames.
datamunge_status evaluate_curve(double u, int order, void* context, datamunge_cad_Vec3d* values) {
    auto& state = *static_cast<CurveEvaluation*>(context);
    return base::guard([&] {
        if (order < 0) {
            const auto value = state.curve.Point(u);
            *values = {value.x, value.y, value.z};
            return;
        }
        evaluate_derivatives(state, u, order);
        for (int i = 0; i <= order; ++i) {
            const auto& value = state.derivatives[Idx(i)];
            values[i] = {value.x, value.y, value.z};
        }
    });
}

/// @brief Supplies speed directly to the native arc-length quadrature.
datamunge_status evaluate_speed(double u, void* context, double* speed) {
    auto& state = *static_cast<CurveEvaluation*>(context);
    return base::guard([&] {
        evaluate_derivatives(state, u, 1);
        *speed = state.derivatives[1].Length();
    });
}

/// @brief Calls the legacy virtual closure test.
datamunge_status evaluate_closed(void* context, datamunge_cad_Tolerance tolerance, int* closed) {
    auto& state = *static_cast<CurveEvaluation*>(context);
    return base::guard([&] {
        *closed = state.curve.IsClosed({tolerance.linear, tolerance.angular, tolerance.relative});
    });
}

/// @brief Converts a native vector to the existing C++ value type.
Vec3d from_native(datamunge_cad_Vec3d value) { return {value.x, value.y, value.z}; }

/// @brief Uses matching object layouts for byte access to packed vectors.
template<class Cpp, class C>
constexpr void check_vector_layout() {
    static_assert(std::is_standard_layout_v<Cpp> && std::is_trivially_copyable_v<Cpp>);
    static_assert(sizeof(Cpp) == sizeof(C));
    static_assert(offsetof(Cpp, x) == offsetof(C, x));
    static_assert(offsetof(Cpp, y) == offsetof(C, y));
    static_assert(offsetof(Cpp, z) == offsetof(C, z));
}

/// @brief Borrows the C++ vectors for native NURBS operations.
datamunge_cad_NurbsCurve3 native_nurbs(int degree, const std::vector<double>& knots,
                                      const std::vector<Vec4d>& controls) {
    check_vector_layout<Vec4d, datamunge_cad_Vec4d>();
    static_assert(offsetof(Vec4d, w) == offsetof(datamunge_cad_Vec4d, w));
    return {degree, datamunge_cvec_f64_of(knots.data(), knots.size()), {controls.data(), controls.size()}};
}

/// @brief Creates a borrowed line value from the C++ object's fields.
datamunge_cad_Line3 native_line(const Vec3d& origin, const Vec3d& direction, double lo, double hi) {
    return {{origin.x, origin.y, origin.z}, {direction.x, direction.y, direction.z}, {lo, hi}};
}

/// @brief Converts a C++ vector into a native value.
datamunge_cad_Vec3d native_vec(const Vec3d& value) { return {value.x, value.y, value.z}; }

/// @brief Reuses the original interval and frame without re-orthonormalizing stored axes.
datamunge_cad_Conic3 conic_value(const Vec3d& center, const Vec3d& x, const Vec3d& y,
                                  double rx, double ry, datamunge_cad_Interval domain) {
    return {native_vec(center), native_vec(x), native_vec(y), rx, ry, domain};
}

/// @brief Selects native evaluation for exact built-in conics and virtual evaluation for subclasses.
struct CurveDispatch {
    CurveEvaluation virtual_state;  ///< State for the legacy callback path.
    datamunge_cad_Conic3 conic{};  ///< State for the native conic callback path.
    datamunge_cad_CurveEval evaluate = evaluate_curve;  ///< Selected point and derivative callback.
    datamunge_cad_CurveClosed closed = evaluate_closed;  ///< Selected closure callback.
    void* context = &virtual_state;  ///< State passed to evaluate and closed.

    CurveDispatch(const Curve3& curve, datamunge_cad_Interval domain) : virtual_state{curve} {
        if (typeid(curve) == typeid(Circle3)) {
            const auto& circle = static_cast<const Circle3&>(curve);
            conic = conic_value(circle.Center(), circle.XAxis(), circle.YAxis(),
                                circle.Radius(), circle.Radius(), domain);
        } else if (typeid(curve) == typeid(Ellipse3)) {
            const auto& ellipse = static_cast<const Ellipse3&>(curve);
            conic = conic_value(ellipse.Center(), ellipse.XAxis(), ellipse.YAxis(),
                                ellipse.MajorRadius(), ellipse.MinorRadius(), domain);
        } else {
            return;
        }
        evaluate = datamunge_cad_conic_evaluate;
        closed = datamunge_cad_conic_closed;
        context = &conic;
    }

    CurveDispatch(const CurveDispatch&) = delete;
    CurveDispatch& operator=(const CurveDispatch&) = delete;
};

/// @brief Adapts the bounding intervals without changing their order.
Box3d from_native(datamunge_cad_Box3d box) {
    Box3d result;
    result.x = {box.x.lo, box.x.hi};
    result.y = {box.y.lo, box.y.hi};
    result.z = {box.z.lo, box.z.hi};
    return result;
}

/// @brief Populates the C++ derivative vector and preserves derived Point overrides.
void conic_derivatives(const Curve3& curve, const datamunge_cad_Conic3& conic, double u,
                        int order, bool overridden_point, std::vector<Vec3d>* out) {
    check_vector_layout<Vec3d, datamunge_cad_Vec3d>();
    if (order < 0) {
        out->clear();
        return;
    }
    out->assign(Idx(order) + 1, Vec3d{});
    if (overridden_point) {
        datamunge_cad_conic_derivatives_before_point_override(&conic, u, out->data(), out->size());
        (*out)[0] = curve.Point(u);
    } else {
        datamunge_cad_conic_derivatives(&conic, u, out->data(), out->size());
    }
}

/// @brief Converts one homogeneous control without changing its weight.
Vec4d from_native(datamunge_cad_Vec4d value) { return {value.x, value.y, value.z, value.w}; }

/// @brief Publishes the legacy partial controls or the complete rational quadratic representation.
bool publish_conic_nurbs(const datamunge_cad_ConicNurbs& result, int* degree,
                         std::vector<double>* knots, std::vector<Vec4d>* controls) {
    if (result.control_count) {
        *degree = 2;
        controls->resize(result.control_count);
        for (std::size_t i = 0; i < result.control_count; ++i) {
            (*controls)[i] = from_native(result.controls[i]);
        }
    }
    if (!result.knot_count) return false;
    knots->assign(result.knots, result.knots + result.knot_count);
    return true;
}

/// @brief Mirrors completed controls before invoking a derived circle's Point override.
struct CircleNurbsOverride {
    const Circle3& curve;  ///< Circle providing the point override.
    const datamunge_cad_ConicNurbs& result;  ///< Controls produced by the C kernel.
    int& degree;  ///< Degree published before the first point evaluation.
    std::vector<Vec4d>& controls;  ///< Caller-visible control polygon.
    std::size_t sampled = 0;  ///< Point evaluations requested by C.
    std::size_t copied = 0;  ///< Completed controls already published.

    /// @brief Publishes the newly completed controls up to the given exclusive index.
    void copy_through(std::size_t end) {
        for (; copied < end; ++copied)
            controls[copied] = from_native(result.controls[copied]);
    }
};

/// @brief Invokes an overridden point evaluator with the legacy partial outputs available.
datamunge_status sample_circle_override(double u, int, void* context, datamunge_cad_Vec3d* point) {
    auto& state = *static_cast<CircleNurbsOverride*>(context);
    return base::guard([&] {
        if (state.sampled == 0) {
            state.degree = 2;
            state.controls.assign(state.result.control_count, Vec4d{});
        } else {
            state.copy_through(2 * state.sampled - 1);
        }
        ++state.sampled;
        *point = native_vec(state.curve.Point(u));
    });
}

/// @brief Writable C++ containers receiving tessellation samples.
struct CurveSamples {
    std::vector<double>& parameters;  ///< Parameters in emitted order.
    std::vector<Vec3d>& points;  ///< Corresponding points.
};

/// @brief Appends a sample to its C++ containers.
datamunge_status emit_sample(double u, datamunge_cad_Vec3d point, void* context) {
    auto& output = *static_cast<CurveSamples*>(context);
    return base::guard([&] {
        output.parameters.push_back(u);
        output.points.push_back(from_native(point));
    });
}

}  // namespace

// ---------------------------------------------------------------------
// Curve3 derived quantities
// ---------------------------------------------------------------------

Vec3d Curve3::Tangent(double u) const {
    CurveEvaluation evaluation{*this};
    datamunge_cad_Vec3d tangent;
    base::check(datamunge_cad_curve_tangent(evaluate_curve, &evaluation, u, &tangent));
    return from_native(tangent);
}

double Curve3::Curvature(double u) const {
    CurveEvaluation evaluation{*this};
    double curvature;
    base::check(datamunge_cad_curve_curvature(evaluate_curve, &evaluation, u, &curvature));
    return curvature;
}

Vec3d Curve3::Normal(double u) const {
    CurveEvaluation evaluation{*this};
    datamunge_cad_Vec3d normal;
    base::check(datamunge_cad_curve_normal(evaluate_curve, &evaluation, u, &normal));
    return from_native(normal);
}

double Curve3::Length(double from, double to, double tolerance) const {
    CurveEvaluation evaluation{*this};
    double length;
    base::check(curve_integrate_speed(evaluate_speed, &evaluation, from, to, tolerance, &length));
    return length;
}

double Curve3::Length(double tolerance) const {
    double lo = 0.0, hi = 0.0;
    Domain(&lo, &hi);
    return Length(lo, hi, tolerance);
}

bool Curve3::ClosestPoint(const Vec3d &point, double *out_u, Vec3d *out_point, const Tolerance &tolerance,
                          int sample_count) const {
    datamunge_cad_Interval domain{};
    Domain(&domain.lo, &domain.hi);
    if (!(domain.hi > domain.lo) || sample_count < 2) return false;
    CurveDispatch evaluation{*this, domain};
    int found;
    datamunge_cad_Vec3d nearest;
    base::check(datamunge_cad_curve_closest(evaluation.evaluate, evaluation.closed, evaluation.context, domain,
        {point.x, point.y, point.z}, {tolerance.linear, tolerance.angular, tolerance.relative},
        sample_count, &found, out_u, out_point ? &nearest : nullptr));
    if (found && out_point) *out_point = from_native(nearest);
    return found != 0;
}

bool Curve3::ContainsPoint(const Vec3d &point, double *out_u, const Tolerance &tolerance) const {
    datamunge_cad_Interval domain{};
    Domain(&domain.lo, &domain.hi);
    CurveDispatch evaluation{*this, domain};
    int contains;
    base::check(datamunge_cad_curve_contains(evaluation.evaluate, evaluation.closed, evaluation.context, domain,
        {point.x, point.y, point.z}, {tolerance.linear, tolerance.angular, tolerance.relative},
        &contains, out_u));
    return contains != 0;
}

void Curve3::Tessellate(std::vector<double> *out_parameters, std::vector<Vec3d> *out_points,
                        double chord_tolerance, double angle_tolerance, int max_samples) const {
    out_parameters->clear();
    out_points->clear();
    datamunge_cad_Interval domain{};
    Domain(&domain.lo, &domain.hi);
    if (!(domain.hi > domain.lo)) return;
    const auto breaks = NaturalBreaks();
    CurveDispatch evaluation{*this, domain};
    CurveSamples output{*out_parameters, *out_points};
    base::check(datamunge_cad_curve_tessellate(evaluation.evaluate, evaluation.context, domain,
        datamunge_cvec_f64_of(breaks.data(), breaks.size()), chord_tolerance, angle_tolerance,
        max_samples, emit_sample, &output));
}

// ---------------------------------------------------------------------
// Line3
// ---------------------------------------------------------------------

Line3::Line3(const Vec3d &origin, const Vec3d &direction, double lo, double hi)
    : origin_(origin), direction_(direction), lo_(lo), hi_(hi) {}

Line3 Line3::FromPoints(const Vec3d &a, const Vec3d &b) {
    const auto line = datamunge_cad_line_from_points({a.x, a.y, a.z}, {b.x, b.y, b.z});
    return Line3(from_native(line.origin), from_native(line.direction), line.domain.lo, line.domain.hi);
}

std::unique_ptr<Curve3> Line3::Clone() const { return std::make_unique<Line3>(*this); }

void Line3::Domain(double *lo, double *hi) const {
    *lo = lo_;
    *hi = hi_;
}

Vec3d Line3::Point(double u) const {
    return from_native(datamunge_cad_line_point(native_line(origin_, direction_, lo_, hi_), u));
}

void Line3::Derivatives(double u, int max_derivative, std::vector<Vec3d> *out) const {
    if (max_derivative < 0) {
        out->clear();
        return;
    }
    out->assign(Idx(max_derivative) + 1, Vec3d{});
    (*out)[0] = Point(u);
    if (max_derivative >= 1) (*out)[1] = direction_;
}

Box3d Line3::Bounds() const {
    if (typeid(*this) == typeid(Line3))
        return from_native(datamunge_cad_line_bounds(native_line(origin_, direction_, lo_, hi_)));
    Box3d box;
    box.Expand(Point(lo_));
    box.Expand(Point(hi_));
    return box;
}

bool Line3::IsClosed(const Tolerance &tolerance) const {
    if (typeid(*this) == typeid(Line3))
        return datamunge_cad_line_closed(native_line(origin_, direction_, lo_, hi_),
            {tolerance.linear, tolerance.angular, tolerance.relative}) != 0;
    return tolerance.SamePoint(Point(lo_), Point(hi_));
}

void Line3::Transform(const Mat4d &transform) {
    const auto line = datamunge_cad_line_transform(native_line(origin_, direction_, lo_, hi_),
        std::bit_cast<datamunge_cad_Mat4d>(transform));
    origin_ = from_native(line.origin);
    direction_ = from_native(line.direction);
}

bool Line3::ToNurbs(int *out_degree, std::vector<double> *out_knots, std::vector<Vec4d> *out_control) const {
    *out_degree = 1;
    if (typeid(*this) == typeid(Line3)) {
        out_knots->resize(4);
        datamunge_cad_Vec4d controls[2];
        datamunge_cad_line_to_nurbs(native_line(origin_, direction_, lo_, hi_), out_knots->data(), controls);
        out_control->assign({from_native(controls[0]), from_native(controls[1])});
        return true;
    }
    *out_knots = {lo_, lo_, hi_, hi_};
    out_control->clear();
    out_control->push_back(Vec4d::FromWeighted(Point(lo_), 1.0));
    out_control->push_back(Vec4d::FromWeighted(Point(hi_), 1.0));
    return true;
}

void Line3::Reverse() {
    const auto start = Point(lo_);
    const auto end = Point(hi_);
    const auto line = datamunge_cad_line_reverse_endpoints(
        {lo_, hi_}, {start.x, start.y, start.z}, {end.x, end.y, end.z});
    origin_ = from_native(line.origin);
    direction_ = from_native(line.direction);
}

double Line3::Length(double from, double to, double) const {
    return datamunge_cad_line_length(native_line(origin_, direction_, lo_, hi_), from, to);
}

// ---------------------------------------------------------------------
// Circle3
// ---------------------------------------------------------------------

Circle3::Circle3(const Vec3d &center, const Vec3d &x_axis, const Vec3d &y_axis, double radius, double start_angle,
                 double end_angle)
    : center_(center), radius_(radius) {
    const auto conic = datamunge_cad_conic_make(native_vec(center), native_vec(x_axis), native_vec(y_axis),
                                                radius, radius, {start_angle, end_angle});
    x_axis_ = from_native(conic.x_axis);
    y_axis_ = from_native(conic.y_axis);
    start_ = conic.domain.lo;
    end_ = conic.domain.hi;
}

Circle3 Circle3::FromCenterNormalRadius(const Vec3d &center, const Vec3d &normal, double radius) {
    const auto conic = datamunge_cad_circle_from_normal(native_vec(center), native_vec(normal), radius);
    Circle3 result;
    result.center_ = center;
    result.x_axis_ = from_native(conic.x_axis);
    result.y_axis_ = from_native(conic.y_axis);
    result.radius_ = radius;
    return result;
}

bool Circle3::FromThreePoints(const Vec3d &a, const Vec3d &b, const Vec3d &c, Circle3 *out,
                              const Tolerance &tolerance) {
    datamunge_cad_Conic3 conic;
    if (!datamunge_cad_circle_from_three_points(native_vec(a), native_vec(b), native_vec(c),
            {tolerance.linear, tolerance.angular, tolerance.relative}, &conic)) return false;
    out->center_ = from_native(conic.center);
    out->x_axis_ = from_native(conic.x_axis);
    out->y_axis_ = from_native(conic.y_axis);
    out->radius_ = conic.radius_x;
    out->start_ = conic.domain.lo;
    out->end_ = conic.domain.hi;
    return true;
}

std::unique_ptr<Curve3> Circle3::Clone() const { return std::make_unique<Circle3>(*this); }

void Circle3::Domain(double *lo, double *hi) const {
    *lo = start_;
    *hi = end_;
}

Vec3d Circle3::Point(double u) const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_});
    return from_native(datamunge_cad_conic_point(&conic, u));
}

void Circle3::Derivatives(double u, int max_derivative, std::vector<Vec3d> *out) const {
    conic_derivatives(*this, conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_}), u,
                      max_derivative, typeid(*this) != typeid(Circle3), out);
}

Box3d Circle3::Bounds() const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_});
    return from_native(datamunge_cad_conic_bounds(&conic));
}

bool Circle3::IsClosed(const Tolerance &tolerance) const {
    return datamunge_cad_conic_full_turn({start_, end_}, tolerance.angular) ||
           tolerance.SamePoint(Point(start_), Point(end_));
}

void Circle3::Transform(const Mat4d &transform) {
    const auto conic = datamunge_cad_conic_transform(
        conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_}),
        std::bit_cast<datamunge_cad_Mat4d>(transform), 1);
    center_ = from_native(conic.center);
    x_axis_ = from_native(conic.x_axis);
    y_axis_ = from_native(conic.y_axis);
    radius_ = conic.radius_x;
}

bool Circle3::ToNurbs(int *out_degree, std::vector<double> *out_knots, std::vector<Vec4d> *out_control) const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_});
    datamunge_cad_ConicNurbs result{};
    if (typeid(*this) == typeid(Circle3)) {
        base::check(datamunge_cad_circle_to_nurbs(&conic, nullptr, nullptr, &result));
        return publish_conic_nurbs(result, out_degree, out_knots, out_control);
    }
    CircleNurbsOverride state{*this, result, *out_degree, *out_control};
    base::check(datamunge_cad_circle_to_nurbs(&conic, sample_circle_override, &state, &result));
    if (!result.knot_count) return false;
    state.copy_through(result.control_count);
    out_knots->assign(result.knots, result.knots + result.knot_count);
    return true;
}

void Circle3::Reverse() {
    const auto conic = datamunge_cad_circle_reverse(
        conic_value(center_, x_axis_, y_axis_, radius_, radius_, {start_, end_}));
    x_axis_ = from_native(conic.x_axis);
    y_axis_ = from_native(conic.y_axis);
}

double Circle3::Length(double from, double to, double) const {
    return datamunge_cad_circle_length(radius_, from, to);
}

// ---------------------------------------------------------------------
// Ellipse3
// ---------------------------------------------------------------------

Ellipse3::Ellipse3(const Vec3d &center, const Vec3d &x_axis, const Vec3d &y_axis, double major_radius,
                   double minor_radius, double start_angle, double end_angle)
    : center_(center), major_(major_radius), minor_(minor_radius) {
    const auto conic = datamunge_cad_conic_make(native_vec(center), native_vec(x_axis), native_vec(y_axis),
                                                major_radius, minor_radius, {start_angle, end_angle});
    x_axis_ = from_native(conic.x_axis);
    y_axis_ = from_native(conic.y_axis);
    start_ = conic.domain.lo;
    end_ = conic.domain.hi;
}

std::unique_ptr<Curve3> Ellipse3::Clone() const { return std::make_unique<Ellipse3>(*this); }

void Ellipse3::Domain(double *lo, double *hi) const {
    *lo = start_;
    *hi = end_;
}

Vec3d Ellipse3::Point(double u) const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_});
    return from_native(datamunge_cad_conic_point(&conic, u));
}

void Ellipse3::Derivatives(double u, int max_derivative, std::vector<Vec3d> *out) const {
    conic_derivatives(*this, conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_}), u,
                      max_derivative, typeid(*this) != typeid(Ellipse3), out);
}

Box3d Ellipse3::Bounds() const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_});
    return from_native(datamunge_cad_conic_bounds(&conic));
}

bool Ellipse3::IsClosed(const Tolerance &tolerance) const {
    return datamunge_cad_conic_full_turn({start_, end_}, tolerance.angular) ||
           tolerance.SamePoint(Point(start_), Point(end_));
}

void Ellipse3::Transform(const Mat4d &transform) {
    const auto conic = datamunge_cad_conic_transform(
        conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_}),
        std::bit_cast<datamunge_cad_Mat4d>(transform), 0);
    center_ = from_native(conic.center);
    x_axis_ = from_native(conic.x_axis);
    y_axis_ = from_native(conic.y_axis);
    major_ = conic.radius_x;
    minor_ = conic.radius_y;
}

bool Ellipse3::ToNurbs(int *out_degree, std::vector<double> *out_knots, std::vector<Vec4d> *out_control) const {
    const auto conic = conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_});
    datamunge_cad_ConicNurbs result{};
    base::check(datamunge_cad_ellipse_to_nurbs(&conic, &result));
    return publish_conic_nurbs(result, out_degree, out_knots, out_control);
}

void Ellipse3::Reverse() {
    const auto conic = datamunge_cad_ellipse_reverse(
        conic_value(center_, x_axis_, y_axis_, major_, minor_, {start_, end_}));
    y_axis_ = from_native(conic.y_axis);
    start_ = conic.domain.lo;
    end_ = conic.domain.hi;
}

// ---------------------------------------------------------------------
// NurbsCurve3
// ---------------------------------------------------------------------

bool NurbsCurve3::Create(int degree, const std::vector<double> &knots, const std::vector<Vec4d> &control,
                         NurbsCurve3 *out, std::string *error) {
    if (datamunge_cad_nurbs_curve_validate(native_nurbs(degree, knots, control)) != DATAMUNGE_OK) {
        if (error) *error = datamunge_last_error();
        return false;
    }
    out->degree_ = degree;
    out->knots_ = knots;
    out->control_ = control;
    return true;
}

bool NurbsCurve3::CreateFromPoints(int degree, const std::vector<double> &knots, const std::vector<Vec3d> &control,
                                   NurbsCurve3 *out, std::string *error) {
    std::vector<Vec4d> weighted;
    weighted.reserve(control.size());
    for (const Vec3d &p : control) weighted.push_back(Vec4d::FromWeighted(p, 1.0));
    return Create(degree, knots, weighted, out, error);
}

bool NurbsCurve3::Interpolate(const std::vector<Vec3d> &points, int degree, Parameterization parameterization,
                              NurbsCurve3 *out) {
    std::vector<double> knots;
    std::vector<Vec4d> control;
    if (!InterpolateCurve(points, degree, parameterization, &knots, &control)) return false;
    out->degree_ = degree;
    out->knots_ = std::move(knots);
    out->control_ = std::move(control);
    return true;
}

bool NurbsCurve3::Approximate(const std::vector<Vec3d> &points, int degree, int control_point_count,
                              Parameterization parameterization, NurbsCurve3 *out) {
    std::vector<double> knots;
    std::vector<Vec4d> control;
    if (!ApproximateCurve(points, degree, control_point_count, parameterization, &knots, &control)) return false;
    out->degree_ = degree;
    out->knots_ = std::move(knots);
    out->control_ = std::move(control);
    return true;
}

bool NurbsCurve3::IsRational(const Tolerance &tolerance) const {
    return datamunge_cad_nurbs_curve_is_rational(native_nurbs(degree_, knots_, control_).control,
        {tolerance.linear, tolerance.angular, tolerance.relative}) != 0;
}

std::unique_ptr<Curve3> NurbsCurve3::Clone() const { return std::make_unique<NurbsCurve3>(*this); }

void NurbsCurve3::Domain(double *lo, double *hi) const {
    KnotDomain(knots_, degree_, static_cast<int>(control_.size()), lo, hi);
}

Vec3d NurbsCurve3::Point(double u) const {
    const auto curve = native_nurbs(degree_, knots_, control_);
    datamunge_cad_Vec4d homogeneous;
    if (curve_point_stack(curve.degree, curve.knots, curve.control, u, &homogeneous))
        return from_native(datamunge_cad_Vec4d_project(homogeneous));
    datamunge_cad_Vec3d point;
    base::check(datamunge_cad_nurbs_curve_projected_point(curve, u, &point));
    return from_native(point);
}

void NurbsCurve3::Derivatives(double u, int max_derivative, std::vector<Vec3d> *out) const {
    check_vector_layout<Vec3d, datamunge_cad_Vec3d>();
    const auto count = max_derivative < 0 ? 0 : Idx(max_derivative) + 1;
    const auto previous = out->size();
    if (count > previous) out->resize(count);
    const auto status = datamunge_cad_nurbs_curve_projected_derivatives(
        native_nurbs(degree_, knots_, control_), u, out->data(), count);
    out->resize(status == DATAMUNGE_OK ? count : previous);
    base::check(status);
}

Box3d NurbsCurve3::Bounds() const {
    return from_native(datamunge_cad_nurbs_curve_control_bounds(native_nurbs(degree_, knots_, control_).control));
}

bool NurbsCurve3::IsClosed(const Tolerance &tolerance) const {
    return datamunge_cad_nurbs_curve_control_closed(native_nurbs(degree_, knots_, control_).control,
        {tolerance.linear, tolerance.angular, tolerance.relative}) != 0;
}

void NurbsCurve3::Transform(const Mat4d &transform) {
    transform_nurbs_controls(control_.data(), control_.size(), transform.m);
}

bool NurbsCurve3::ToNurbs(int *out_degree, std::vector<double> *out_knots, std::vector<Vec4d> *out_control) const {
    *out_degree = degree_;
    *out_knots = knots_;
    *out_control = control_;
    return true;
}

void NurbsCurve3::Reverse() { ReverseCurve(&knots_, &control_); }

std::vector<double> NurbsCurve3::NaturalBreaks() const {
    std::vector<double> breaks;
    for (const KnotSpan &span : InteriorKnots(knots_, degree_, static_cast<int>(control_.size()))) {
        breaks.push_back(span.value);
    }
    return breaks;
}

bool NurbsCurve3::InsertKnot(double u, int multiplicity) {
    return datamunge::cad::InsertKnot(degree_, &knots_, &control_, u, multiplicity);
}

int NurbsCurve3::RemoveKnot(double u, int times, double tolerance) {
    return datamunge::cad::RemoveKnot(degree_, &knots_, &control_, u, times, tolerance);
}

bool NurbsCurve3::ElevateDegree(int times) {
    return datamunge::cad::ElevateDegree(&degree_, &knots_, &control_, times);
}

bool NurbsCurve3::Split(double u, NurbsCurve3 *left, NurbsCurve3 *right) const {
    std::vector<double> left_knots;
    std::vector<Vec4d> left_control;
    std::vector<double> right_knots;
    std::vector<Vec4d> right_control;
    if (!SplitCurve(degree_, knots_, control_, u, &left_knots, &left_control, &right_knots, &right_control)) {
        return false;
    }
    left->degree_ = degree_;
    left->knots_ = std::move(left_knots);
    left->control_ = std::move(left_control);
    right->degree_ = degree_;
    right->knots_ = std::move(right_knots);
    right->control_ = std::move(right_control);
    return true;
}

bool CurveToNurbs(const Curve3 &curve, NurbsCurve3 *out) {
    int degree = 0;
    std::vector<double> knots;
    std::vector<Vec4d> control;
    if (!curve.ToNurbs(&degree, &knots, &control)) return false;
    std::string error;
    return NurbsCurve3::Create(degree, knots, control, out, &error);
}

}  // namespace cad
