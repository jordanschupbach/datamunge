/// @file proportion_test.cpp
/// @brief C++ wrappers over the C API in proportion_test.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/proportion_test.h>
#include <datamunge/stats/proportion_test.hpp>

namespace datamunge::stats {

/// @brief Conversion of C results.
namespace {

/// @brief Runs @p call on a fresh C record and returns the owned C++ result.
template <class F>
HypothesisTestResult run_c(F&& call) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(call(&r));
  HypothesisTestResult out;
  try {
    out.statistic      = r.statistic;
    out.parameter1     = r.parameter1;
    out.parameter2     = r.parameter2;
    out.p_value        = r.p_value;
    out.estimate1      = r.estimate1;
    out.estimate2      = r.estimate2;
    out.conf_int_lower = r.conf_int_lower;
    out.conf_int_upper = r.conf_int_upper;
    out.has_conf_int   = r.has_conf_int != 0;
    out.alternative    = static_cast<Alternative>(r.alternative);
    out.method         = r.method ? r.method : "";
  } catch (...) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    throw;
  }
  datamunge_stats_HypothesisTestResult_clear(&r);
  return out;
}

/// @brief The C alternative.
datamunge_stats_Alternative c_alt(Alternative a) {
  return static_cast<datamunge_stats_Alternative>(a);
}

} // namespace

HypothesisTestResult proportion_test_one_sample(
    std::size_t successes,
    std::size_t n,
    double      p,
    Alternative alternative,
    bool        correct,
    double      conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_proportion_test_one_sample(successes, n, p, c_alt(alternative), correct ? 1 : 0,
                                                      conf_level, r);
  });
}

HypothesisTestResult proportion_test_two_sample(
    std::size_t successes1,
    std::size_t n1,
    std::size_t successes2,
    std::size_t n2,
    Alternative alternative,
    bool        correct,
    double      conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_proportion_test_two_sample(successes1, n1, successes2, n2, c_alt(alternative),
                                                      correct ? 1 : 0, conf_level, r);
  });
}

HypothesisTestResult binomial_test(
    std::size_t successes,
    std::size_t n,
    double      p,
    Alternative alternative,
    double      conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_binomial_test(successes, n, p, c_alt(alternative), conf_level, r);
  });
}

ProportionDifferenceInterval newcombe_difference_interval(
    std::size_t successes1, std::size_t n1, std::size_t successes2, std::size_t n2,
    double confidence_level) {
  datamunge_stats_ProportionDifferenceInterval out{};
  base::check(datamunge_stats_newcombe_difference_interval(successes1, n1, successes2, n2, confidence_level, &out));
  return {out.difference, out.lower, out.upper};
}

RiskRatioInterval risk_ratio_score_interval(
    std::size_t successes1, std::size_t n1, std::size_t successes2, std::size_t n2,
    double confidence_level) {
  datamunge_stats_RiskRatioInterval out{};
  base::check(datamunge_stats_risk_ratio_score_interval(successes1, n1, successes2, n2, confidence_level, &out));
  return {out.has_estimate ? std::optional<double>(out.estimate) : std::nullopt, out.lower, out.upper};
}

PoissonRateInterval poisson_rate_interval(std::size_t events, double exposure,
                                         double confidence_level) {
  datamunge_stats_PoissonRateInterval out{};
  base::check(datamunge_stats_poisson_rate_interval(events, exposure, confidence_level, &out));
  return {out.has_estimate ? std::optional<double>(out.estimate) : std::nullopt, out.lower, out.upper};
}

PoissonRateInterval poisson_rate_ratio_interval(std::size_t events1, double exposure1,
                                               std::size_t events2, double exposure2,
                                               double confidence_level) {
  datamunge_stats_PoissonRateInterval out{};
  base::check(
      datamunge_stats_poisson_rate_ratio_interval(events1, exposure1, events2, exposure2, confidence_level, &out));
  return {out.has_estimate ? std::optional<double>(out.estimate) : std::nullopt, out.lower, out.upper};
}

HypothesisTestResult cochran_armitage_test(const std::vector<std::size_t>& successes,
                                           const std::vector<std::size_t>& trials,
                                           const std::vector<double>& scores, Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_cochran_armitage_test(successes.data(), successes.size(), trials.data(), trials.size(),
                                                 scores.data(), scores.size(), c_alt(alternative), r);
  });
}

} // namespace datamunge::stats
