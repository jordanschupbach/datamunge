#include <datamunge/fda/pspline.hpp>

/// @file pspline.cpp
/// @brief P-spline fits and diagnostics (wrapper over pspline.h).

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/pspline.h>

#include <algorithm>
#include <vector>

namespace datamunge::fda {
/// @brief Internal conversions between the C and C++ P-spline types.
namespace {

/// @brief Borrowed C view of a basis.
/// @param b Basis.
/// @return The view.
datamunge_fda_BSplineBasisView view_of(const BSplineBasis& b) {
    return {b.degree(), b.knots().data(), b.knots().size(), b.basis_size()};
}

} // namespace

std::vector<double> PSplineFitResult::predict(const std::vector<double>& points) const {
    const auto v = view_of(basis);
    std::vector<double> out(points.size(), 0.0);
    base::check(datamunge_fda_pspline_predict(&v, coefficients.data(), coefficients.size(), points.data(),
                                              points.size(), out.data()));
    return out;
}

double PSplineFitResult::gcv() const noexcept {
    return datamunge_fda_pspline_gcv(observations, effective_degrees_of_freedom, residual_sum_of_squares);
}

std::vector<double> PSplineFitResult::loo_residuals() const {
    std::vector<double> out(residuals.size());
    base::check(datamunge_fda_pspline_loo_residuals(residuals.data(), residuals.size(), leverage.data(),
                                                    leverage.size(), out.data()));
    return out;
}

double PSplineFitResult::loo_cv() const {
    double out = 0.0;
    base::check(datamunge_fda_pspline_loo_cv(residuals.data(), residuals.size(), leverage.data(), leverage.size(),
                                             &out));
    return out;
}

linalg::DenseMatrix<double> pspline_difference_matrix(std::size_t coefficient_count,
                                                      std::size_t penalty_order) {
    if (penalty_order == 0 || coefficient_count <= penalty_order)
        base::check(datamunge_fda_pspline_difference_matrix(coefficient_count, penalty_order, nullptr));
    linalg::DenseMatrix<double> difference(coefficient_count - penalty_order, coefficient_count, 0.0);
    base::check(datamunge_fda_pspline_difference_matrix(coefficient_count, penalty_order, difference.data().data()));
    return difference;
}

linalg::DenseMatrix<double> pspline_penalty_matrix(std::size_t coefficient_count,
                                                   std::size_t penalty_order) {
    if (penalty_order == 0 || coefficient_count <= penalty_order)
        base::check(datamunge_fda_pspline_penalty_matrix(coefficient_count, penalty_order, nullptr));
    linalg::DenseMatrix<double> penalty(coefficient_count, coefficient_count, 0.0);
    base::check(datamunge_fda_pspline_penalty_matrix(coefficient_count, penalty_order, penalty.data().data()));
    return penalty;
}

PSplineFitResult fit_pspline(const std::vector<double>& x,
                             const std::vector<double>& y,
                             const BSplineBasis&        basis,
                             PSplineOptions             opts) {
    const auto v = view_of(basis);
    datamunge_fda_PSplineFit c{};
    base::check(datamunge_fda_fit_pspline(x.data(), x.size(), y.data(), y.size(), &v, opts.lambda,
                                          opts.penalty_order, &c));
    struct Release {
        datamunge_fda_PSplineFit* p;
        ~Release() { datamunge_fda_PSplineFit_clear(p); }
    } release{&c};
    const std::size_t K = c.basis_size, n = c.observations;
    PSplineFitResult result;
    result.basis = basis;
    result.coefficients.assign(c.coefficients, c.coefficients + K);
    result.fitted.assign(c.fitted, c.fitted + n);
    result.residuals.assign(c.residuals, c.residuals + n);
    result.penalty_matrix = linalg::DenseMatrix<double>(K, K, 0.0);
    std::copy(c.penalty_matrix, c.penalty_matrix + K * K, result.penalty_matrix.data().begin());
    result.lambda = c.lambda;
    result.penalty_order = c.penalty_order;
    result.residual_sum_of_squares = c.residual_sum_of_squares;
    result.total_sum_of_squares = c.total_sum_of_squares;
    result.penalty = c.penalty;
    result.objective = c.objective;
    result.r_squared = c.r_squared;
    result.adjusted_r_squared = c.adjusted_r_squared;
    result.effective_degrees_of_freedom = c.effective_degrees_of_freedom;
    result.residual_degrees_of_freedom = c.residual_degrees_of_freedom;
    result.observations = n;
    result.leverage.assign(c.leverage, c.leverage + n);
    return result;
}

PSplineFitResult fit_pspline(const std::vector<double>& x,
                             const std::vector<double>& y,
                             std::size_t                degree,
                             std::size_t                basis_size,
                             PSplineOptions             opts) {
    double* raw = nullptr;
    std::size_t count = 0;
    base::check(datamunge_fda_pspline_uniform_knots(x.data(), x.size(), degree, basis_size, &raw, &count));
    std::vector<double> knots(raw, raw + count);
    datamunge_free(raw);
    return fit_pspline(x, y, BSplineBasis(degree, std::move(knots)), opts);
}

} // namespace datamunge::fda
