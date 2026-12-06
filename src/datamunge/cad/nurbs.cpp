// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
#include <datamunge/cad/nurbs.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/cad/nurbs.h>

#include "nurbs_impl.h"

#include <algorithm>
#include <cstring>

namespace datamunge::cad {
namespace {

inline std::size_t Idx(int i) { return static_cast<std::size_t>(i); }

/// @brief Borrows a read-only knot vector.
datamunge_cvec_f64 knot_view(const std::vector<double>& knots) {
    return datamunge_cvec_f64_of(knots.data(), knots.size());
}

/// @brief Borrows homogeneous control bytes without aliasing C++ objects through C types.
datamunge_cad_NurbsControl control_view(const std::vector<Vec4d>& control) {
    static_assert(std::is_standard_layout_v<Vec4d> && std::is_trivially_copyable_v<Vec4d>);
    static_assert(sizeof(Vec4d) == sizeof(datamunge_cad_Vec4d));
    static_assert(offsetof(Vec4d, x) == offsetof(datamunge_cad_Vec4d, x));
    static_assert(offsetof(Vec4d, y) == offsetof(datamunge_cad_Vec4d, y));
    static_assert(offsetof(Vec4d, z) == offsetof(datamunge_cad_Vec4d, z));
    static_assert(offsetof(Vec4d, w) == offsetof(datamunge_cad_Vec4d, w));
    return {control.data(), control.size()};
}

/// @brief Borrows Cartesian samples as bytes with the native three-double representation.
const void* sample_bytes(const std::vector<Vec3d>& samples) {
    static_assert(std::is_standard_layout_v<Vec3d> && std::is_trivially_copyable_v<Vec3d>);
    static_assert(sizeof(Vec3d) == sizeof(datamunge_cad_Vec3d));
    static_assert(offsetof(Vec3d, x) == offsetof(datamunge_cad_Vec3d, x));
    static_assert(offsetof(Vec3d, y) == offsetof(datamunge_cad_Vec3d, y));
    static_assert(offsetof(Vec3d, z) == offsetof(datamunge_cad_Vec3d, z));
    return samples.data();
}

/// @brief Restores the legacy homogeneous value type.
Vec4d from_native(datamunge_cad_Vec4d point) { return {point.x, point.y, point.z, point.w}; }

/// @brief Converts the maximum derivative order into a vector length.
std::size_t derivative_count(int order) { return order < 0 ? 0 : Idx(order) + 1; }

/// @brief Copies a packed derivative matrix into C++ row vectors.
template<class T>
void unpack_derivatives(const std::vector<T>& values, std::size_t rows, std::size_t cols,
                        std::vector<std::vector<T>>* out) {
    out->resize(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const T* row = values.data() + i * cols;
        (*out)[i].assign(row, row + cols);
    }
}

/// @brief Creates packed derivative storage with a checked size.
template<class T>
std::vector<T> derivative_storage(std::size_t rows, std::size_t cols) {
    if (cols && rows > std::vector<T>().max_size() / cols)
        throw std::length_error("NURBS derivative matrix is too large");
    return std::vector<T>(rows * cols);
}

}  // namespace

// ---------------------------------------------------------------------
// Knot vectors
// ---------------------------------------------------------------------

bool ValidateKnotVector(const std::vector<double> &knots, int degree, int control_point_count, std::string *error) {
    const auto status = datamunge_cad_nurbs_validate_knots(knot_view(knots), degree, control_point_count);
    if (error && status != DATAMUNGE_OK) *error = datamunge_last_error();
    return status == DATAMUNGE_OK;
}

std::vector<double> ClampedUniformKnots(int degree, int control_point_count) {
    if (degree < 1 || control_point_count <= degree) return {};
    std::vector<double> knots(Idx(control_point_count) + Idx(degree) + 1);
    base::check(datamunge_cad_nurbs_clamped_uniform_knots(
        degree, control_point_count, datamunge_vec_f64_of(knots.data(), knots.size())));
    return knots;
}

bool IsClamped(const std::vector<double> &knots, int degree) {
    return datamunge_cad_nurbs_is_clamped(knot_view(knots), degree);
}

void KnotDomain(const std::vector<double> &knots, int degree, int control_point_count, double *out_lo,
                double *out_hi) {
    const auto domain = datamunge_cad_nurbs_knot_domain(knot_view(knots), degree, control_point_count);
    *out_lo = domain.lo;
    *out_hi = domain.hi;
}

std::vector<KnotSpan> InteriorKnots(const std::vector<double> &knots, int degree, int control_point_count) {
    const auto view = knot_view(knots);
    const auto count = datamunge_cad_nurbs_interior_knots(view, degree, control_point_count, nullptr, 0);
    std::vector<datamunge_cad_KnotSpan> spans(count);
    datamunge_cad_nurbs_interior_knots(view, degree, control_point_count, spans.data(), spans.size());
    std::vector<KnotSpan> result;
    result.reserve(count);
    for (const auto& span : spans) result.push_back({span.value, span.multiplicity});
    return result;
}

int FindSpan(int degree, const std::vector<double> &knots, double u, int control_point_count) {
    return datamunge_cad_nurbs_find_span(degree, knot_view(knots), u, control_point_count);
}

void BasisFunctions(int span, double u, int degree, const std::vector<double> &knots, double *out) {
    base::check(datamunge_cad_nurbs_basis_functions(span, u, degree, knot_view(knots), out));
}

void BasisFunctionDerivatives(int span, double u, int degree, int max_derivative, const std::vector<double> &knots,
                              std::vector<std::vector<double>> *out) {
    const auto rows = derivative_count(max_derivative), cols = derivative_count(degree);
    if (!rows || !cols) {
        out->assign(rows, std::vector<double>(cols));
        return;
    }
    auto values = derivative_storage<double>(rows, cols);
    base::check(datamunge_cad_nurbs_basis_derivatives(
        span, u, degree, knot_view(knots), datamunge_mat_f64_of(values.data(), rows, cols)));
    unpack_derivatives(values, rows, cols, out);
}

double BasisFunctionDirect(int i, int degree, const std::vector<double> &knots, double u) {
    return datamunge_cad_nurbs_basis_direct(i, degree, knot_view(knots), u);
}

Vec4d CurvePointHomogeneous(int degree, const std::vector<double> &knots, const std::vector<Vec4d> &control,
                            double u) {
    datamunge_cad_Vec4d result;
    const auto knots_view = knot_view(knots);
    const auto controls = control_view(control);
    if (!curve_point_stack(degree, knots_view, controls, u, &result))
        base::check(datamunge_cad_nurbs_curve_point(degree, knots_view, controls, u, &result));
    return from_native(result);
}

void CurveDerivativesHomogeneous(int degree, const std::vector<double> &knots, const std::vector<Vec4d> &control,
                                 double u, int max_derivative, std::vector<Vec4d> *out) {
    out->assign(derivative_count(max_derivative), Vec4d{0, 0, 0, 0});
    base::check(datamunge_cad_nurbs_curve_derivatives(
        degree, knot_view(knots), control_view(control), u, out->data(), out->size()));
}

void RationalDerivatives(const std::vector<Vec4d> &homogeneous, int max_derivative, std::vector<Vec3d> *out) {
    static_assert(std::is_standard_layout_v<Vec3d> && std::is_trivially_copyable_v<Vec3d>);
    static_assert(sizeof(Vec3d) == sizeof(datamunge_cad_Vec3d));
    static_assert(offsetof(Vec3d, x) == offsetof(datamunge_cad_Vec3d, x));
    static_assert(offsetof(Vec3d, y) == offsetof(datamunge_cad_Vec3d, y));
    static_assert(offsetof(Vec3d, z) == offsetof(datamunge_cad_Vec3d, z));
    out->assign(derivative_count(max_derivative), Vec3d{});
    datamunge_cad_nurbs_rational_derivatives(control_view(homogeneous), out->data(), out->size());
}

// ---------------------------------------------------------------------
// Shape-preserving operations
// ---------------------------------------------------------------------

namespace {

/// @brief Copies packed native controls into the existing C++ value type.
std::vector<Vec4d> copy_controls(const datamunge_cad_Vec4d* data, std::size_t n) {
    std::vector<Vec4d> points(n);
    if (n) std::memcpy(static_cast<void*>(points.data()), data, n * sizeof(*data));
    return points;
}

/// @brief Owns a native edit until both C++ outputs can be assigned.
struct CurveEdit {
    datamunge_cad_NurbsEdit data{};  ///< Native edit, possibly empty for a no-op.

    CurveEdit() = default;
    CurveEdit(const CurveEdit&) = delete;
    CurveEdit& operator=(const CurveEdit&) = delete;
    const double* borrowed = nullptr;  ///< Scratch knot buffer, when provided.
    ~CurveEdit() {
        if (!borrowed || data.knots != borrowed) datamunge_cad_nurbs_edit_free(&data);
    }

    /// @brief Leaves the caller's arrays alone for an empty edit.
    void publish(std::vector<double>* knots, std::vector<Vec4d>* control) const {
        if (!data.control_count) return;
        std::vector<double> updated_knots;
        if (data.knot_count) updated_knots.assign(data.knots, data.knots + data.knot_count);
        auto updated_points = copy_controls(data.control, data.control_count);
        if (data.knot_count) *knots = std::move(updated_knots);
        *control = std::move(updated_points);
    }
};

/// @brief Supplies the result vectors directly to edits with known output bounds.
struct CurveEditBuffers {
    std::vector<double> knots;  ///< Zeroed output knots.
    std::vector<Vec4d> controls;  ///< Zeroed output controls.
    datamunge_cad_NurbsScratch scratch;  ///< Packed output views.
    CurveEdit result;  ///< Releases a native heap result if it needed more capacity.

    CurveEditBuffers(std::size_t knot_count, std::size_t point_count)
        : knots(knot_count), controls(point_count, Vec4d{0, 0, 0, 0}),
          scratch{knots.data(), knots.size(), controls.data(), controls.size()} {
        result.borrowed = knots.data();
    }

    /// @brief Transfers the borrowed vectors or copies a separately allocated result.
    void publish(std::vector<double>* out_knots, std::vector<Vec4d>* out_control) {
        if (!result.data.control_count) return;
        if (result.data.knots == scratch.knots) {
            knots.resize(result.data.knot_count);
            controls.resize(result.data.control_count);
            *out_knots = std::move(knots);
            *out_control = std::move(controls);
        } else {
            result.publish(out_knots, out_control);
        }
    }
};

/// @brief Retains the legacy boolean result for an inapplicable edit.
bool edit_succeeded(datamunge_status status) {
    if (status == DATAMUNGE_INVALID_ARGUMENT) return false;
    base::check(status);
    return true;
}

}  // namespace

bool InsertKnot(int degree, std::vector<double> *knots, std::vector<Vec4d> *control, double u, int multiplicity) {
    if (multiplicity <= 0) return true;
    if (degree < 1 || Idx(degree) >= control->size()) return false;
    const auto extra = Idx(std::min(degree, multiplicity));
    CurveEditBuffers edit(knots->size() + extra, control->size() + extra);
    if (!edit_succeeded(datamunge_cad_nurbs_insert_scratch(
            degree, knot_view(*knots), control_view(*control), u, multiplicity, &edit.scratch, &edit.result.data)))
        return false;
    edit.publish(knots, control);
    return true;
}

bool RefineKnots(int degree, std::vector<double> *knots, std::vector<Vec4d> *control,
                 const std::vector<double> &new_knots) {
    if (new_knots.empty()) return true;
    if (new_knots.size() <= 16) {
        const auto input = knot_view(*knots);
        const auto points = control_view(*control);
        if (!edit_shape(degree, input, points) ||
            new_knots.size() >= static_cast<std::size_t>(INT_MAX) - input.size) return false;
        double sorted[16];
        int first, last;
        if (!prepare_refinement(degree, input, points, knot_view(new_knots), sorted, &first, &last))
            return false;
        std::vector<double> updated_knots(input.size + new_knots.size());
        std::vector<Vec4d> updated_points(points.count + new_knots.size(), Vec4d{0, 0, 0, 0});
        if (degree == 3) {
            refine_controls(3, input, points, sorted, new_knots.size(), first, last,
                            updated_knots.data(), updated_points.data());
        } else {
            refine_controls(degree, input, points, sorted, new_knots.size(), first, last,
                            updated_knots.data(), updated_points.data());
        }
        *knots = std::move(updated_knots);
        *control = std::move(updated_points);
        return true;
    }
    CurveEditBuffers edit(knots->size() + new_knots.size(), control->size() + new_knots.size());
    if (!edit_succeeded(datamunge_cad_nurbs_refine_scratch(
            degree, knot_view(*knots), control_view(*control), knot_view(new_knots), &edit.scratch, &edit.result.data)))
        return false;
    edit.publish(knots, control);
    return true;
}

int RemoveKnot(int degree, std::vector<double> *knots, std::vector<Vec4d> *control, double u, int times,
               double tolerance) {
    CurveEdit result;
    int removed = 0;
    if (!edit_succeeded(datamunge_cad_nurbs_remove_knot(
            degree, knot_view(*knots), control_view(*control), u, times, tolerance, &removed, &result.data)))
        return 0;
    result.publish(knots, control);
    return removed;
}

bool ElevateDegree(int *degree, std::vector<double> *knots, std::vector<Vec4d> *control, int times) {
    if (times <= 0) return true;
    const auto capacity = elevation_capacity(control->size(), *degree, times);
    CurveEditBuffers edit(capacity, capacity);
    if (!edit_succeeded(datamunge_cad_nurbs_elevate_scratch(
            *degree, knot_view(*knots), control_view(*control), times, &edit.scratch, &edit.result.data)))
        return false;
    edit.publish(knots, control);
    if (edit.result.data.control_count) *degree += times;
    return true;
}

bool SplitCurve(int degree, const std::vector<double> &knots, const std::vector<Vec4d> &control, double u,
                std::vector<double> *left_knots, std::vector<Vec4d> *left_control,
                std::vector<double> *right_knots, std::vector<Vec4d> *right_control) {
    CurveEdit left, right;
    if (!edit_succeeded(datamunge_cad_nurbs_split_curve(
            degree, knot_view(knots), control_view(control), u, &left.data, &right.data)))
        return false;
    left.publish(left_knots, left_control);
    right.publish(right_knots, right_control);
    return true;
}

void ReverseCurve(std::vector<double> *knots, std::vector<Vec4d> *control) {
    datamunge_cad_nurbs_reverse_curve(datamunge_vec_f64_of(knots->data(), knots->size()),
                                      control->data(), control->size());
}

BezierSegments DecomposeCurve(int degree, const std::vector<double> &knots, const std::vector<Vec4d> &control) {
    BezierSegments result;
    result.degree = degree;
    datamunge_cad_NurbsBezier data{};
    const std::unique_ptr<datamunge_cad_NurbsBezier, decltype(&datamunge_cad_nurbs_bezier_free)>
        release(&data, datamunge_cad_nurbs_bezier_free);
    if (!edit_succeeded(datamunge_cad_nurbs_decompose_curve(degree, knot_view(knots), control_view(control), &data)))
        return result;
    const auto width = Idx(degree) + 1;
    result.breakpoints.assign(data.breakpoints, data.breakpoints + data.breakpoint_count);
    result.segments.reserve(data.segment_count);
    for (std::size_t i = 0; i < data.segment_count; ++i)
        result.segments.push_back(copy_controls(data.controls + i * width, width));
    return result;
}

// ---------------------------------------------------------------------
// Fitting
// ---------------------------------------------------------------------

std::vector<double> ComputeParameters(const std::vector<Vec3d> &points, Parameterization kind) {
    std::vector<double> parameters(points.size());
    base::check(datamunge_cad_nurbs_parameters(sample_bytes(points),
        static_cast<datamunge_cad_NurbsParameterization>(kind),
        datamunge_vec_f64_of(parameters.data(), parameters.size())));
    return parameters;
}

bool InterpolateCurve(const std::vector<Vec3d> &points, int degree, Parameterization parameterization,
                      std::vector<double> *out_knots, std::vector<Vec4d> *out_control) {
    return InterpolateCurveWithParameters(points, degree, ComputeParameters(points, parameterization),
                                          out_knots, out_control);
}

bool InterpolateCurveWithParameters(const std::vector<Vec3d> &points, int degree,
                                    const std::vector<double> &parameters, std::vector<double> *out_knots,
                                    std::vector<Vec4d> *out_control) {
    if (points.size() != parameters.size()) return false;
    CurveEdit result;
    if (!edit_succeeded(datamunge_cad_nurbs_interpolate_curve(
            sample_bytes(points), degree, knot_view(parameters), &result.data)))
        return false;
    result.publish(out_knots, out_control);
    return true;
}

bool InterpolateHomogeneous(const std::vector<Vec4d> &points, int degree, const std::vector<double> &parameters,
                            std::vector<double> *out_knots, std::vector<Vec4d> *out_control) {
    CurveEdit result;
    if (!edit_succeeded(datamunge_cad_nurbs_interpolate_homogeneous(
            control_view(points), degree, knot_view(parameters), &result.data)))
        return false;
    result.publish(out_knots, out_control);
    return true;
}

bool ApproximateCurve(const std::vector<Vec3d> &points, int degree, int control_point_count,
                      Parameterization parameterization, std::vector<double> *out_knots,
                      std::vector<Vec4d> *out_control) {
    CurveEdit result;
    int fitted;
    if (!edit_succeeded(datamunge_cad_nurbs_approximate_curve(
            sample_bytes(points), points.size(), degree, control_point_count,
            static_cast<datamunge_cad_NurbsParameterization>(parameterization), &fitted, &result.data)))
        return false;
    result.publish(out_knots, out_control);
    return fitted != 0;
}

// ---------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------

Vec4d SurfacePointHomogeneous(int degree_u, int degree_v, const std::vector<double> &knots_u,
                              const std::vector<double> &knots_v, const std::vector<Vec4d> &control, int count_u,
                              int count_v, double u, double v) {
    datamunge_cad_Vec4d result;
    base::check(datamunge_cad_nurbs_surface_point(degree_u, degree_v, knot_view(knots_u), knot_view(knots_v),
        control_view(control), count_u, count_v, u, v, &result));
    return from_native(result);
}

void SurfaceDerivativesHomogeneous(int degree_u, int degree_v, const std::vector<double> &knots_u,
                                   const std::vector<double> &knots_v, const std::vector<Vec4d> &control,
                                   int count_u, int count_v, double u, double v, int max_derivative,
                                   std::vector<std::vector<Vec4d>> *out) {
    const auto count = derivative_count(max_derivative);
    auto values = derivative_storage<Vec4d>(count, count);
    base::check(datamunge_cad_nurbs_surface_derivatives(
        degree_u, degree_v, knot_view(knots_u), knot_view(knots_v),
        control_view(control), count_u, count_v, u, v, values.data(), count));
    unpack_derivatives(values, count, count, out);
}

void RationalSurfaceDerivatives(const std::vector<std::vector<Vec4d>> &homogeneous, int max_derivative,
                                std::vector<std::vector<Vec3d>> *out) {
    const auto count = derivative_count(max_derivative);
    auto values = derivative_storage<Vec3d>(count, count);
    std::vector<datamunge_cad_NurbsControl> rows;
    rows.reserve(homogeneous.size());
    for (const auto& row : homogeneous) rows.push_back(control_view(row));
    datamunge_cad_nurbs_rational_surface_derivatives(rows.data(), rows.size(), values.data(), count);
    unpack_derivatives(values, count, count, out);
}

bool SurfaceIsoCurve(int degree_u, int degree_v, const std::vector<double> &knots_u,
                     const std::vector<double> &knots_v, const std::vector<Vec4d> &control, int count_u,
                     int count_v, bool fix_u, double fixed_value, int *out_degree,
                     std::vector<double> *out_knots, std::vector<Vec4d> *out_control) {
    const int degree = fix_u ? degree_u : degree_v;
    const auto knots = knot_view(fix_u ? knots_u : knots_v);
    const int count = fix_u ? count_v : count_u;
    if (count < 0 || datamunge_cad_nurbs_find_span(degree, knots, fixed_value, fix_u ? count_u : count_v) < 0)
        return false;
    std::vector<Vec4d> points(Idx(count));
    int found;
    base::check(datamunge_cad_nurbs_surface_iso_controls(
        degree, knots, control_view(control),
        count_u, count_v, fix_u, fixed_value, points.data(), &found));
    if (!found) return false;
    *out_control = std::move(points);
    *out_knots = fix_u ? knots_v : knots_u;
    *out_degree = fix_u ? degree_v : degree_u;
    return true;
}

bool InsertKnotSurface(int degree_u, int degree_v, std::vector<double> *knots_u, std::vector<double> *knots_v,
                       std::vector<Vec4d> *control, int *count_u, int *count_v, bool in_u, double value,
                       int multiplicity) {
    if (multiplicity <= 0) return true;
    const int degree = in_u ? degree_u : degree_v;
    auto* knots = in_u ? knots_u : knots_v;
    CurveEdit result;
    if (!edit_succeeded(datamunge_cad_nurbs_insert_surface_knot(
            degree, knot_view(*knots), control_view(*control), *count_u, *count_v,
            in_u, value, multiplicity, &result.data)))
        return false;
    result.publish(knots, control);
    if (result.data.control_count) *(in_u ? count_u : count_v) = static_cast<int>(knots->size()) - degree - 1;
    return true;
}

}  // namespace cad
