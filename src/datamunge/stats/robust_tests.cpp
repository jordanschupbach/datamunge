/// @file robust_tests.cpp
/// @brief C++ wrappers over the C robust two-sample tests (stats/robust_tests.h).

#include <datamunge/stats/robust_tests.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/robust_tests.h>

namespace datamunge::stats {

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

datamunge_stats_Alternative c_alt(Alternative a) { return static_cast<datamunge_stats_Alternative>(a); }

} // namespace

HypothesisTestResult yuen_test(const std::vector<double>& x, const std::vector<double>& y, double trim,
                              Alternative alternative, double conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_yuen_test(x.data(), x.size(), y.data(), y.size(), trim, c_alt(alternative), conf_level, r);
  });
}

HypothesisTestResult brunner_munzel_test(const std::vector<double>& x, const std::vector<double>& y,
                                        Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_brunner_munzel_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

CliffsDeltaResult cliffs_delta(const std::vector<double>& x, const std::vector<double>& y, double conf_level) {
  datamunge_stats_CliffsDeltaResult c{};
  base::check(datamunge_stats_cliffs_delta(x.data(), x.size(), y.data(), y.size(), conf_level, &c));
  CliffsDeltaResult out{c.estimate, c.standard_error, std::nullopt};
  if (c.has_confidence_interval) out.confidence_interval = std::pair{c.lower, c.upper};
  return out;
}

} // namespace datamunge::stats
