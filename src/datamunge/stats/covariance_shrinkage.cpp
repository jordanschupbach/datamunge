/// @file covariance_shrinkage.cpp
/// @brief C++ wrappers over the C API in covariance_shrinkage.h.

#include <datamunge/stats/covariance_shrinkage.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/covariance_shrinkage.hpp>

#include <utility>

namespace datamunge::stats {
/// @brief Conversion of C results.
namespace {

/// @brief Runs a C estimator on @p observations and converts its owned result.
template <class F>
CovarianceShrinkageResult run_c(F&& estimator, const linalg::DenseMatrix<double>& observations, bool assume_centered) {
    datamunge_stats_CovarianceShrinkageResult c{};
    base::check(estimator(
        datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()),
        assume_centered ? 1 : 0, &c));
    struct Release {
        datamunge_stats_CovarianceShrinkageResult* p;
        ~Release() { datamunge_stats_CovarianceShrinkageResult_clear(p); }
    } release{&c};
    const std::size_t p = c.p;
    return CovarianceShrinkageResult{
        linalg::DenseMatrix<double>(p, p, std::vector<double>(c.covariance, c.covariance + p * p)),
        std::vector<double>(c.location, c.location + p), c.shrinkage, c.target_variance};
}

} // namespace

CovarianceShrinkageResult ledoit_wolf_covariance(const linalg::DenseMatrix<double>& observations, bool assume_centered) {
    return run_c(datamunge_stats_ledoit_wolf_covariance, observations, assume_centered);
}

CovarianceShrinkageResult oracle_approximating_covariance(const linalg::DenseMatrix<double>& observations,
    bool assume_centered) {
    return run_c(datamunge_stats_oracle_approximating_covariance, observations, assume_centered);
}

} // namespace datamunge::stats
