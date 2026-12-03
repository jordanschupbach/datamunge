/// @file multivariate_normality.cpp
/// @brief Mardia and Henze–Zirkler tests (wrapper over the C API in multivariate_normality.h).

#include <datamunge/stats/multivariate_normality.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/multivariate_normality.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

MardiaTestResult mardia_test(const linalg::DenseMatrix<double>& observations) {
    datamunge_stats_MardiaTestResult c{};
    base::check(datamunge_stats_mardia_test(cview(observations), &c));
    return {c.skewness, c.kurtosis, c.skewness_chi_squared, c.skewness_df, c.skewness_p_value, c.kurtosis_z,
        c.kurtosis_p_value};
}

HenzeZirklerTestResult henze_zirkler_test(const linalg::DenseMatrix<double>& observations) {
    datamunge_stats_HenzeZirklerTestResult c{};
    base::check(datamunge_stats_henze_zirkler_test(cview(observations), &c));
    return {c.statistic, c.bandwidth, c.mean_log, c.standard_deviation_log, c.p_value};
}

} // namespace datamunge::stats
