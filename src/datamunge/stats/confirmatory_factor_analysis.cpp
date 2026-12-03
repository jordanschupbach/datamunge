/// @file confirmatory_factor_analysis.cpp
/// @brief Maximum likelihood confirmatory factor analysis (wrapper over confirmatory_factor_analysis.h).

#include <datamunge/stats/confirmatory_factor_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/confirmatory_factor_analysis.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ CFA types.
namespace {

/// @brief C view of one model matrix and its mask.
datamunge_stats_CFAParameters cparameters(const CFAParameters& p) {
    return {datamunge_cmat_f64_of(p.values.data().data(), p.values.rows(), p.values.cols()),
            datamunge_cmat_u8_of(p.free_entries.data().data(), p.free_entries.rows(), p.free_entries.cols())};
}

/// @brief Dense matrix copied from a row-major C array.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

} // namespace

CFAFit fit_confirmatory_factor_analysis(const linalg::DenseMatrix<double>& empirical_covariance,
    const CFASpecification& specification, const CFAOptions& options) {
    const datamunge_stats_CFASpecification spec{cparameters(specification.loadings),
                                                cparameters(specification.factor_covariance),
                                                cparameters(specification.residual_covariance)};
    const datamunge_stats_CFAOptions o{options.max_iterations, options.tolerance};
    datamunge_stats_CFAFit c{};
    base::check(datamunge_stats_fit_confirmatory_factor_analysis(
        datamunge_cmat_f64_of(empirical_covariance.data().data(), empirical_covariance.rows(),
                              empirical_covariance.cols()),
        &spec, &o, &c));
    struct Release {
        datamunge_stats_CFAFit* f;
        ~Release() { datamunge_stats_CFAFit_clear(f); }
    } release{&c};
    const std::size_t p = c.p, k = c.k;
    return {matrix(c.loadings, p, k), matrix(c.factor_covariance, k, k), matrix(c.residual_covariance, p, p),
            matrix(c.implied_covariance, p, p), matrix(c.covariance_residuals, p, p), c.discrepancy,
            c.degrees_of_freedom, static_cast<CFAStatus>(c.status)};
}

} // namespace datamunge::stats
