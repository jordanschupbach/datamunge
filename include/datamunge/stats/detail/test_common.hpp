#pragma once

/// @file test_common.hpp
/// @brief Finite-domain checks and cancellation-free tails shared by classical tests
///        (inline wrappers over the C API in test_common.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/test_common.h>

#include <algorithm>
#include <cmath>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/hypothesis_test_result.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::stats::detail {
/// @brief Rejects unknown alternatives instead of silently selecting a tail.
/// @param a Requested alternative.
/// @throws std::invalid_argument Unknown enumerator.
inline void check_alternative(Alternative a) {
  base::check(datamunge_stats_detail_check_alternative(static_cast<datamunge_stats_Alternative>(a)));
}
/// @brief Requires a finite confidence level strictly between zero and one.
/// @param level Requested confidence level.
/// @throws std::invalid_argument Invalid level.
inline void check_confidence(double level) {
  base::check(datamunge_stats_detail_check_confidence(level));
}
/// @brief Requires finite observations and a minimum count; no values are omitted.
/// @param x Sample.
/// @param minimum Minimum allowed length.
/// @throws std::invalid_argument Too few values or a nonfinite value.
inline void check_sample(const std::vector<double>& x, std::size_t minimum = 1) {
  base::check(datamunge_stats_detail_check_sample(x.data(), x.size(), minimum));
}
/// @brief Extended-precision sample moments for means and variances.
struct TestMoments {
  long double mean;     ///< Arithmetic mean.
  long double variance; ///< Sample variance with n-1 denominator.
};
/// @brief Computes finite-sample moments without raw second-moment subtraction.
/// @param x At least two finite observations (validated here).
/// @return Extended-precision mean and variance; zero variance is allowed.
inline TestMoments test_moments(const std::vector<double>& x) {
  datamunge_stats_TestMoments m{};
  base::check(datamunge_stats_detail_test_moments(x.data(), x.size(), &m));
  return {m.mean, m.variance};
}
/// @brief Standard-normal p-value computed directly with erfc in the selected tail.
/// @param z Signed standardized statistic.
/// @param a Valid alternative.
/// @return Probability in [0,1], including infinite-statistic limits.
inline double normal_test_p(double z, Alternative a) {
  double p = 0;
  base::check(datamunge_stats_detail_normal_test_p(z, static_cast<datamunge_stats_Alternative>(a), &p));
  return p;
}
/// @brief Student p-value using the small lower tail by symmetry, avoiding 1-CDF.
/// @param t Signed t statistic.
/// @param df Positive degrees of freedom.
/// @param a Valid alternative.
/// @return Probability in [0,1].
inline double student_test_p(double t, double df, Alternative a) {
  double p = 0;
  base::check(datamunge_stats_detail_student_test_p(t, df, static_cast<datamunge_stats_Alternative>(a), &p));
  return p;
}
/// @brief Upper F tail via the complementary incomplete-beta identity.
/// @param x Nonnegative F statistic (possibly infinity).
/// @param df1 Positive numerator degrees of freedom.
/// @param df2 Positive denominator degrees of freedom.
/// @return P(F>=x), evaluated without subtracting an almost-one CDF.
inline double f_test_survival(double x, double df1, double df2) {
  double p = 0;
  base::check(datamunge_stats_detail_f_test_survival(x, df1, df2, &p));
  return p;
}
/// @brief Upper chi-square tail using the upper incomplete-gamma continued fraction.
/// @param x Nonnegative chi-square statistic (possibly infinity).
/// @param df Positive degrees of freedom.
/// @return P(chi-square>=x), retaining small representable probabilities.
inline double chi_squared_test_survival(double x, double df) {
  return datamunge_stats_detail_chi_squared_test_survival(x, df);
}
/// @brief Logarithm of a binomial coefficient in extended precision.
/// @param n Nonnegative total.
/// @param k Count in [0,n].
/// @return log(n choose k).
inline long double test_log_choose(std::size_t n, std::size_t k) {
  return datamunge_stats_detail_test_log_choose(n, k);
}
/// @brief Exact binomial tail or probability-ordered two-sided sum.
/// @param x Observed count in [0,n].
/// @param n Positive trial count.
/// @param p Null probability in [0,1].
/// @param a Valid alternative.
/// @return Finite-support probability; two-sided ordering uses a relative 1e-7 tolerance.
inline double binomial_test_p(std::size_t x, std::size_t n, double p, Alternative a) {
  double out = 0;
  base::check(datamunge_stats_detail_binomial_test_p(x, n, p, static_cast<datamunge_stats_Alternative>(a), &out));
  return out;
}
} // namespace datamunge::stats::detail
