/// @file likelihood_tests.cpp
/// @brief C++ API over the C implementation (datamunge/stats/likelihood_tests.h).

#include <datamunge/stats/likelihood_tests.h>
#include <datamunge/stats/likelihood_tests.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts a C result.
/// @param c C result.
/// @return C++ result.
RestrictionTestResult from_c(const datamunge_stats_RestrictionTestResult& c) {
  RestrictionTestResult r;
  r.statistic = c.statistic;
  r.rank = c.rank;
  r.p_value = c.p_value;
  r.method = c.method;
  return r;
}

} // namespace

RestrictionTestResult wald_test(const MaximumLikelihoodFit& fit, const linalg::DenseMatrix<double>& restrictions,
                                const std::vector<double>& values, bool robust) {
  const auto& v = robust ? fit.robust_covariance : fit.covariance;
  datamunge_stats_RestrictionTestResult c{};
  base::check(datamunge_stats_wald_test(datamunge_cvec_f64_of(fit.estimate.data(), fit.estimate.size()), view(v),
                                        view(restrictions), values.data(), values.size(), robust, &c));
  return from_c(c);
}

RestrictionTestResult score_test(const MaximumLikelihoodFit& at_restricted, std::size_t rank) {
  datamunge_stats_RestrictionTestResult c{};
  base::check(datamunge_stats_score_test(at_restricted.estimate.size(), view(at_restricted.score_contributions),
                                         at_restricted.observed_information.rows(), view(at_restricted.covariance),
                                         rank, &c));
  return from_c(c);
}

RestrictionTestResult likelihood_ratio_test(double full_log_likelihood, double restricted_log_likelihood,
                                            std::size_t rank) {
  datamunge_stats_RestrictionTestResult c{};
  base::check(datamunge_stats_likelihood_ratio_test(full_log_likelihood, restricted_log_likelihood, rank, &c));
  return from_c(c);
}

} // namespace datamunge::stats
