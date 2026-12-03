/// @file gls.cpp
/// @brief Generalized least squares (wrapper over the C API in gls.h).

#include <datamunge/stats/gls.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gls.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts (and releases) a C fit.
GeneralizedLeastSquaresResult take(datamunge_stats_GeneralizedLeastSquaresResult& c) {
    struct Release {
        datamunge_stats_GeneralizedLeastSquaresResult* p;
        ~Release() { datamunge_stats_GeneralizedLeastSquaresResult_clear(p); }
    } release{&c};
    return {std::vector<double>(c.coefficients, c.coefficients + c.p),
            linalg::DenseMatrix<double>(c.p, c.p, std::vector<double>(c.covariance, c.covariance + c.p * c.p)),
            std::vector<double>(c.fitted, c.fitted + c.n), std::vector<double>(c.residuals, c.residuals + c.n),
            c.log_likelihood};
}

} // namespace

GeneralizedLeastSquaresResult generalized_least_squares(
    const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
    const linalg::DenseMatrix<double>& residual_covariance) {
    datamunge_stats_GeneralizedLeastSquaresResult c{};
    base::check(datamunge_stats_generalized_least_squares(cview(design), response.data(), response.size(),
                                                         cview(residual_covariance), &c));
    return take(c);
}

StructuredGlsResult structured_gls(const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
                                   GlsCorrelation structure, const StructuredGlsOptions& options) {
    const datamunge_stats_StructuredGlsOptions o{options.groups.data(), options.groups.size(), options.tolerance,
                                                 options.max_iterations, options.boundary_margin};
    datamunge_stats_StructuredGlsResult c{};
    base::check(datamunge_stats_structured_gls(cview(design), response.data(), response.size(),
                                              static_cast<int>(structure), &o, &c));
    const double correlation = c.correlation, variance = c.residual_variance;
    const bool converged = c.converged != 0, boundary = c.at_boundary != 0;
    return {take(c.fit), correlation, variance, converged, boundary};
}

} // namespace datamunge::stats
