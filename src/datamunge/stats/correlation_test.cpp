/// @file correlation_test.cpp
/// @brief C++ wrappers over the C API in correlation_test.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/correlation_test.h>
#include <datamunge/stats/correlation_test.hpp>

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

HypothesisTestResult pearson_correlation_test(
    const std::vector<double>& x,
    const std::vector<double>& y,
    Alternative                alternative,
    double                     conf_level) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_pearson_correlation_test(x.data(), x.size(), y.data(), y.size(),
                                                    c_alt(alternative), conf_level, r);
  });
}

HypothesisTestResult spearman_correlation_test(
    const std::vector<double>& x,
    const std::vector<double>& y,
    Alternative                alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_spearman_correlation_test(x.data(), x.size(), y.data(), y.size(),
                                                     c_alt(alternative), r);
  });
}

KendallTau kendall_tau(const std::vector<double>& x, const std::vector<double>& y) {
  datamunge_stats_KendallTau c{};
  base::check(datamunge_stats_kendall_tau(x.data(), x.size(), y.data(), y.size(), &c));
  KendallTau r;
  r.concordant = c.concordant;
  r.discordant = c.discordant;
  r.ties_x     = c.ties_x;
  r.ties_y     = c.ties_y;
  r.ties_xy    = c.ties_xy;
  r.tau_a      = c.tau_a;
  r.tau_b      = c.tau_b;
  return r;
}

} // namespace datamunge::stats
