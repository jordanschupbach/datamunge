/// @file dirichlet_regression.cpp
/// @brief Dirichlet regression (wrapper over dirichlet_regression.h).

#include <datamunge/stats/dirichlet_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/dirichlet_regression.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ types.
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Dense matrix copied from a row-major C array.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

} // namespace

DirichletPrediction DirichletRegression::predict(const linalg::DenseMatrix<double>& mean_design,
                                                 const linalg::DenseMatrix<double>& precision_design) const {
    const std::size_t n = mean_design.rows(), d = mean_coefficients.cols();
    DirichletPrediction out{linalg::DenseMatrix<double>(n, d, 0.0), std::vector<double>(n),
                            linalg::DenseMatrix<double>(n, d, 0.0)};
    base::check(datamunge_stats_dirichlet_predict(cview(mean_coefficients), precision_coefficients.data(),
                                                  precision_coefficients.size(), base, cview(mean_design),
                                                  cview(precision_design), out.mean.data().data(),
                                                  out.precision.data(), out.alpha.data().data()));
    return out;
}

DirichletRegression dirichlet_regression(const linalg::DenseMatrix<double>& mean_design,
                                         const linalg::DenseMatrix<double>& precision_design,
                                         const linalg::DenseMatrix<double>& response,
                                         const DirichletRegressionOptions& options) {
    const datamunge_stats_DirichletRegressionOptions o{options.base, options.compress_boundaries ? 1 : 0,
                                                       options.max_iterations, options.tolerance};
    datamunge_stats_DirichletRegression c{};
    base::check(datamunge_stats_dirichlet_regression(cview(mean_design), cview(precision_design), cview(response),
                                                     &o, &c));
    struct Release {
        datamunge_stats_DirichletRegression* f;
        ~Release() { datamunge_stats_DirichletRegression_clear(f); }
    } release{&c};
    const std::size_t n = c.n, d = c.d, p = c.p, q = c.q;
    DirichletRegression fit;
    fit.mean_coefficients = matrix(c.mean_coefficients, p, d);
    fit.mean_standard_errors = matrix(c.mean_standard_errors, p, d);
    fit.precision_coefficients.assign(c.precision_coefficients, c.precision_coefficients + q);
    fit.precision_standard_errors.assign(c.precision_standard_errors, c.precision_standard_errors + q);
    if (c.covariance_size)
        fit.covariance = matrix(c.covariance, c.covariance_size, c.covariance_size);
    fit.log_likelihood = c.log_likelihood;
    fit.aic = c.aic;
    fit.bic = c.bic;
    fit.observations = n;
    fit.parameters = c.parameters;
    fit.iterations = c.iterations;
    fit.converged = c.converged != 0;
    fit.base = c.base;
    fit.compressed = c.compressed != 0;
    fit.fitted.mean = matrix(c.fitted_mean, n, d);
    fit.fitted.precision.assign(c.fitted_precision, c.fitted_precision + n);
    fit.fitted.alpha = matrix(c.fitted_alpha, n, d);
    fit.standardized_residuals = matrix(c.standardized_residuals, n, d);
    return fit;
}

} // namespace datamunge::stats
