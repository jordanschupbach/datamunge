// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#include <datamunge/cad/math.hpp>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <datamunge/base/bridge.hpp>

#include "math_impl.h"

namespace datamunge::cad {
namespace {

/// @brief Adapts a vector to the native representation.
datamunge_cad_Vec3d native(const Vec3d& v) { return {v.x, v.y, v.z}; }
/// @brief Copies the row-major C++ matrix into the corresponding C value.
datamunge_cad_Mat3d native(const Mat3d& a) { return std::bit_cast<datamunge_cad_Mat3d>(a); }
/// @copydoc native(const Mat3d&)
datamunge_cad_Mat4d native(const Mat4d& a) { return std::bit_cast<datamunge_cad_Mat4d>(a); }

/// @brief Adapts a native vector to C++ coordinates.
Vec3d wrap(datamunge_cad_Vec3d v) { return {v.x, v.y, v.z}; }
/// @brief Copies native row-major elements into the C++ matrix layout.
Mat3d wrap(const datamunge_cad_Mat3d& a) { return std::bit_cast<Mat3d>(a); }
/// @copydoc wrap(const datamunge_cad_Mat3d&)
Mat4d wrap(const datamunge_cad_Mat4d& a) { return std::bit_cast<Mat4d>(a); }

/// @brief Adapts convergence options to C.
datamunge_cad_SolveOptions native(const SolveOptions& options) {
    return {options.max_iterations, options.f_tol, options.x_tol};
}

/// @brief Adapts the native stopping reason and numerical result.
SolveResult wrap(datamunge_cad_SolveResult result) {
    return {static_cast<SolveStatus>(result.status), result.iterations, result.residual};
}

/// @brief Invokes a C++ scalar callback without unwinding through C.
datamunge_status scalar_eval(double x, void* context, double* value) {
    return base::guard([&] { *value = (**static_cast<const std::function<double(double)>**>(context))(x); });
}

/// @brief Invokes a C++ function and derivative without unwinding through C.
datamunge_status derivative_eval(double x, void* context, double* value, double* derivative) {
    return base::guard([&] {
        *value = (**static_cast<const std::function<double(double, double*)>**>(context))(x, derivative);
    });
}

/// @brief Adapts a native dense solve to optional growth of a C++ output vector.
template<auto Solve>
bool solve_dense(datamunge_cmat_f64 a, const std::vector<double>& b, std::vector<double>* out, double tol) {
    if (!out) return false;
    const auto rhs = datamunge_cvec_f64_of(b.data(), b.size());
    int solved;
    if (out->size() == a.cols) {
        base::check(Solve(a, rhs, datamunge_vec_f64_of(out->data(), out->size()), tol, &solved));
    } else {
        std::vector<double> x(a.cols);
        base::check(Solve(a, rhs, datamunge_vec_f64_of(x.data(), x.size()), tol, &solved));
        if (solved) *out = x;
    }
    return solved != 0;
}

}  // namespace

Vec3d Vec3d::AnyPerpendicular() const {
    return from_native(datamunge_cad_Vec3d_any_perpendicular(native()));
}

Interval Interval::operator*(const Interval &o) const {
    return from_native(datamunge_cad_Interval_multiply(native(), o.native()));
}

Mat3d Mat3d::Zero() {
    return wrap(datamunge_cad_Mat3d_zero());
}

Mat3d Mat3d::FromColumns(const Vec3d &c0, const Vec3d &c1, const Vec3d &c2) {
    return wrap(datamunge_cad_Mat3d_from_columns(native(c0), native(c1), native(c2)));
}

Mat3d Mat3d::FromRows(const Vec3d &r0, const Vec3d &r1, const Vec3d &r2) {
    return wrap(datamunge_cad_Mat3d_from_rows(native(r0), native(r1), native(r2)));
}

Mat3d Mat3d::Rotation(const Vec3d &axis, double angle) {
    return wrap(datamunge_cad_Mat3d_rotation(native(axis), angle));
}

Vec3d Mat3d::operator*(const Vec3d &v) const {
    return wrap(datamunge_cad_Mat3d_multiply_vector(native(*this), native(v)));
}

Mat3d Mat3d::operator*(const Mat3d &o) const {
    return wrap(datamunge_cad_Mat3d_multiply(native(*this), native(o)));
}

Mat3d Mat3d::operator+(const Mat3d &o) const {
    return wrap(datamunge_cad_Mat3d_add(native(*this), native(o)));
}

Mat3d Mat3d::operator*(double s) const {
    return wrap(datamunge_cad_Mat3d_scale(native(*this), s));
}

double Mat3d::Determinant() const {
    return datamunge_cad_Mat3d_determinant(native(*this));
}

Mat3d Mat3d::Transposed() const {
    return wrap(datamunge_cad_Mat3d_transpose(native(*this)));
}

bool Mat3d::Inverse(Mat3d *out, const Tolerance &tol) const {
    datamunge_cad_Mat3d result;
    if (!datamunge_cad_Mat3d_inverse(native(*this), &result, tol.linear)) return false;
    *out = wrap(result);
    return true;
}

bool Mat3d::Solve(const Vec3d &b, Vec3d *out, const Tolerance &tol) const {
    datamunge_cad_Vec3d result;
    if (!datamunge_cad_Mat3d_solve(native(*this), native(b), &result, tol.linear)) return false;
    *out = wrap(result);
    return true;
}

Mat4d Mat4d::Translation(const Vec3d &t) {
    return wrap(datamunge_cad_Mat4d_translation(native(t)));
}

Mat4d Mat4d::Scaling(const Vec3d &s) {
    return wrap(datamunge_cad_Mat4d_scaling(native(s)));
}

Mat4d Mat4d::Rotation(const Vec3d &axis, double angle) {
    return wrap(datamunge_cad_Mat4d_rotation(native(axis), angle));
}

Mat4d Mat4d::Frame(const Vec3d &origin, const Vec3d &z_axis, const Vec3d &x_axis) {
    return wrap(datamunge_cad_Mat4d_frame(native(origin), native(z_axis), native(x_axis)));
}

Mat3d Mat4d::LinearPart() const {
    return wrap(datamunge_cad_Mat4d_linear_part(native(*this)));
}

Mat4d Mat4d::operator*(const Mat4d &o) const {
    Mat4d result;
    multiply_transform(m, o.m, result.m);
    return result;
}

Vec3d Mat4d::TransformPoint(const Vec3d &p) const {
    return wrap(transform_point(m, native(p)));
}

Vec3d Mat4d::TransformVector(const Vec3d &v) const {
    return wrap(transform_vector(m, native(v)));
}

Vec3d Mat4d::TransformNormal(const Vec3d &n) const {
    return wrap(datamunge_cad_Mat4d_transform_normal(native(*this), native(n)));
}

double Mat4d::LinearDeterminant() const {
    return datamunge_cad_Mat4d_linear_determinant(native(*this));
}

bool Mat4d::Inverse(Mat4d *out, const Tolerance &tol) const {
    datamunge_cad_Mat4d result;
    if (!datamunge_cad_Mat4d_inverse(native(*this), &result, tol.linear)) return false;
    *out = wrap(result);
    return true;
}

void MatrixNd::SetIdentity() {
    datamunge_cad_matrix_identity(datamunge_mat_f64_of(a_.data(), rows_, cols_));
}

MatrixNd MatrixNd::Transposed() const {
    MatrixNd r(cols_, rows_);
    datamunge_cad_matrix_transpose(datamunge_cmat_f64_of(a_.data(), rows_, cols_),
        datamunge_mat_f64_of(r.a_.data(), r.rows_, r.cols_));
    return r;
}

MatrixNd MatrixNd::operator*(const MatrixNd &o) const {
    MatrixNd r(rows_, o.cols_);
    datamunge_cad_matrix_multiply(datamunge_cmat_f64_of(a_.data(), rows_, cols_),
        datamunge_cmat_f64_of(o.a_.data(), o.rows_, o.cols_), datamunge_mat_f64_of(r.a_.data(), r.rows_, r.cols_));
    return r;
}

std::vector<double> MatrixNd::operator*(const std::vector<double> &v) const {
    std::vector<double> r(rows_);
    datamunge_cad_matrix_multiply_vector(datamunge_cmat_f64_of(a_.data(), rows_, cols_),
        datamunge_cvec_f64_of(v.data(), v.size()), datamunge_vec_f64_of(r.data(), r.size()));
    return r;
}

bool MatrixNd::SolveLU(const std::vector<double> &b, std::vector<double> *out, double tol) const {
    if (rows_ != cols_ || b.size() != rows_) return false;
    return solve_dense<datamunge_cad_matrix_solve_lu>(
        datamunge_cmat_f64_of(a_.data(), rows_, cols_), b, out, tol);
}

bool MatrixNd::SolveCholesky(const std::vector<double> &b, std::vector<double> *out, double tol) const {
    if (rows_ != cols_ || b.size() != rows_) return false;
    return solve_dense<datamunge_cad_matrix_solve_cholesky>(
        datamunge_cmat_f64_of(a_.data(), rows_, cols_), b, out, tol);
}

bool MatrixNd::SolveLeastSquares(const std::vector<double> &b, std::vector<double> *out, double tol) const {
    if (b.size() != rows_ || rows_ < cols_ || cols_ == 0) return false;
    return solve_dense<datamunge_cad_matrix_solve_least_squares>(
        datamunge_cmat_f64_of(a_.data(), rows_, cols_), b, out, tol);
}

bool Svd(const MatrixNd &a, MatrixNd *u, std::vector<double> *s, MatrixNd *v) {
    const std::size_t k = std::min(a.Rows(), a.Cols());
    if (k == 0) return false;
    MatrixNd left, right;
    datamunge_mat_f64 left_view{}, right_view{};
    if (u) {
        left = MatrixNd(a.Rows(), k);
        left_view = left.native_output();
    }
    if (v) {
        right = MatrixNd(a.Cols(), k);
        right_view = right.native_output();
    }
    std::vector<double> values(k);
    base::check(datamunge_cad_matrix_svd(a.native(), u ? &left_view : nullptr,
        datamunge_vec_f64_of(values.data(), k), v ? &right_view : nullptr));
    *s = values;
    if (u) *u = std::move(left);
    if (v) *v = std::move(right);
    return true;
}

int MatrixRank(const MatrixNd &a, double relative_tolerance) {
    if (a.Rows() == 0 || a.Cols() == 0) return -1;
    std::size_t rank;
    base::check(datamunge_cad_matrix_rank(a.native(), relative_tolerance, &rank));
    return static_cast<int>(rank);
}

int NullSpace(const MatrixNd &a, std::vector<std::vector<double>> *basis, double relative_tolerance) {
    basis->clear();
    if (a.Rows() == 0 || a.Cols() == 0) return -1;
    double* raw;
    std::size_t count;
    base::check(datamunge_cad_matrix_nullspace(a.native(), relative_tolerance, &raw, &count));
    const std::unique_ptr<double, decltype(&datamunge_free)> data(raw, datamunge_free);
    basis->reserve(count);
    for (std::size_t j = 0; j < count; ++j) {
        const double* row = data.get() + j * a.Cols();
        basis->emplace_back(row, row + a.Cols());
    }
    return static_cast<int>(count);
}

// ---------------------------------------------------------------------
// Root finding and minimization
// ---------------------------------------------------------------------

SolveResult NewtonBracketed(const std::function<double(double, double*)>& f, double a, double b, double* root,
                            const SolveOptions& opt) {
    const auto* context = &f;
    datamunge_cad_SolveResult result;
    base::check(datamunge_cad_newton_bracketed(derivative_eval, &context, a, b, root, native(opt), &result));
    return wrap(result);
}

SolveResult BrentRoot(const std::function<double(double)>& f, double a, double b, double* root,
                      const SolveOptions& opt) {
    const auto* context = &f;
    datamunge_cad_SolveResult result;
    base::check(datamunge_cad_brent_root(scalar_eval, &context, a, b, root, native(opt), &result));
    return wrap(result);
}

SolveResult BrentMinimize(const std::function<double(double)>& f, double a, double b, double* arg_min,
                          double* min_value, const SolveOptions& opt) {
    const auto* context = &f;
    datamunge_cad_SolveResult result;
    base::check(datamunge_cad_brent_minimize(scalar_eval, &context, a, b, arg_min, min_value, native(opt), &result));
    return wrap(result);
}

namespace {

/// @brief State for adapting native evaluation views to the C++ callback.
struct SystemEvaluation {
    const std::function<void(const std::vector<double>&, std::vector<double>*, MatrixNd*)>& evaluate;  ///< User callback.
    const std::vector<double>& x;  ///< Caller-owned accepted parameters.
    std::vector<double> residual;  ///< Residual storage for the C++ callback.
    std::vector<double> trial;  ///< Temporary parameters for the C++ callback.
    MatrixNd jacobian;  ///< Jacobian storage for the C++ callback.
};

/// @brief Evaluates a C++ system callback and copies its fixed-size outputs to native views.
template<bool KeepResidual>
datamunge_status system_eval(datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
    auto& state = *static_cast<SystemEvaluation*>(context);
    return base::guard([&] {
        const auto* parameters = &state.x;
        if (x.data != state.x.data()) {
            state.trial.assign(x.data, x.data + x.size);
            parameters = &state.trial;
        }
        if constexpr (KeepResidual) state.residual.resize(r.size);
        else state.residual.assign(r.size, 0.0);
        if (state.jacobian.Rows() == j.rows && state.jacobian.Cols() == j.cols) {
            state.jacobian.Fill(0.0);
        } else {
            state.jacobian = MatrixNd(j.rows, j.cols);
        }
        state.evaluate(*parameters, &state.residual, &state.jacobian);
        if (state.residual.size() != r.size || state.jacobian.Rows() != j.rows || state.jacobian.Cols() != j.cols)
            throw std::invalid_argument("CAD solver callback changed the residual or Jacobian shape");
        std::copy(state.residual.begin(), state.residual.end(), r.data);
        std::copy_n(&state.jacobian(0, 0), j.rows * j.cols, j.data);
    });
}

}  // namespace

SolveResult NewtonSolve(const std::function<void(const std::vector<double> &, std::vector<double> *, MatrixNd *)> &residual_and_jacobian,
                        std::vector<double> *x, const SolveOptions &opt) {
    SystemEvaluation context{residual_and_jacobian, *x, {}, {}, {}};
    datamunge_cad_SolveResult result;
    base::check(datamunge_cad_newton_solve(system_eval<true>, &context, datamunge_vec_f64_of(x->data(), x->size()),
        native(opt), &result));
    return wrap(result);
}

SolveResult LevenbergMarquardt(const std::function<void(const std::vector<double> &, std::vector<double> *, MatrixNd *)> &residual_and_jacobian,
                               std::vector<double> *x, std::size_t residual_count, const SolveOptions &opt,
                               double lambda0) {
    SystemEvaluation context{residual_and_jacobian, *x, {}, {}, {}};
    datamunge_cad_SolveResult result;
    base::check(datamunge_cad_levenberg_marquardt(system_eval<false>, &context, datamunge_vec_f64_of(x->data(), x->size()),
        residual_count, native(opt), lambda0, &result));
    return wrap(result);
}

// ---------------------------------------------------------------------
// Quadrature
// ---------------------------------------------------------------------

void GaussLegendreRule(int n, std::vector<double>* nodes, std::vector<double>* weights) {
    const auto count = n > 0 ? static_cast<std::size_t>(n) : 0U;
    if (nodes == weights) {
        std::vector<double> temporary(count);
        weights->resize(count);
        base::check(datamunge_cad_gauss_legendre_rule(n, temporary.data(), weights->data()));
        return;
    }
    nodes->resize(count);
    weights->resize(count);
    base::check(datamunge_cad_gauss_legendre_rule(n, nodes->data(), weights->data()));
}

double GaussLegendre(const std::function<double(double)>& f, double a, double b, int n) {
    const auto* context = &f;
    double value = 0.0;
    base::check(datamunge_cad_gauss_legendre(scalar_eval, &context, a, b, n, &value));
    return value;
}

double AdaptiveQuadrature(const std::function<double(double)>& f, double a, double b, double abs_tol,
                          int max_depth, double* out_error) {
    const auto* context = &f;
    double value = 0.0;
    base::check(datamunge_cad_adaptive_quadrature(scalar_eval, &context, a, b, abs_tol, max_depth, &value, out_error));
    return value;
}

}  // namespace datamunge::cad
