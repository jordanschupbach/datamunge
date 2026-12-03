/// @file chi_squared_test.cpp
/// @brief C++ wrappers over the C API in chi_squared_test.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/chi_squared_test.h>
#include <datamunge/stats/chi_squared_test.hpp>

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

} // namespace

HypothesisTestResult chi_squared_goodness_of_fit(
    const std::vector<double>& observed,
    const std::vector<double>& expected_probabilities) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_chi_squared_goodness_of_fit(observed.data(), observed.size(),
                                                       expected_probabilities.data(),
                                                       expected_probabilities.size(), r);
  });
}

HypothesisTestResult power_divergence_test(
    const std::vector<double>& observed, const std::vector<double>& expected_probabilities,
    double power, std::size_t estimated_parameters) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_power_divergence_test(observed.data(), observed.size(),
                                                 expected_probabilities.data(),
                                                 expected_probabilities.size(), power,
                                                 estimated_parameters, r);
  });
}

HypothesisTestResult chi_squared_test_independence(
    const std::vector<double>& table,
    std::size_t                nrows,
    std::size_t                ncols,
    bool                       correct) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_chi_squared_test_independence(table.data(), table.size(), nrows, ncols,
                                                         correct ? 1 : 0, r);
  });
}

} // namespace datamunge::stats
