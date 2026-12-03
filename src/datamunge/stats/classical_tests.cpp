/// @file classical_tests.cpp
/// @brief C++ wrappers over the C API in classical_tests.h.
#include <datamunge/stats/classical_tests.h>
#include <datamunge/stats/classical_tests.hpp>

#include <datamunge/base/bridge.hpp>

#include <cstdint>
#include <type_traits>

namespace datamunge::stats {
/// @brief Conversions to and from the C API.
namespace {

static_assert(std::is_same_v<int, std::int32_t>, "Cochran Q passes int rows as int32 views");
static_assert(sizeof(std::array<std::size_t, 4>) == 4 * sizeof(std::size_t),
              "Mantel-Haenszel strata are passed as a flat size_t array");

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
datamunge_stats_Alternative c_alt(Alternative a) { return static_cast<datamunge_stats_Alternative>(a); }

/// @brief Contiguous C views of @p rows.
template <class T, class View>
std::vector<View> views(const std::vector<std::vector<T>>& rows) {
  std::vector<View> v;
  v.reserve(rows.size());
  for (const auto& r : rows) v.push_back(View{r.data(), r.size(), 1});
  return v;
}

} // namespace

HypothesisTestResult mann_whitney_test(const std::vector<double>& x, const std::vector<double>& y,
                                       Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_mann_whitney_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult siegel_tukey_test(const std::vector<double>& x, const std::vector<double>& y,
                                       Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_siegel_tukey_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult ansari_bradley_test(const std::vector<double>& x, const std::vector<double>& y,
                                         Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_ansari_bradley_test(x.data(), x.size(), y.data(), y.size(), c_alt(alternative), r);
  });
}

HypothesisTestResult kendall_w_test(const std::vector<std::vector<double>>& blocks) {
  const auto v = views<double, datamunge_cvec_f64>(blocks);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_kendall_w_test(v.data(), v.size(), r);
  });
}

HypothesisTestResult page_trend_test(const std::vector<std::vector<double>>& blocks) {
  const auto v = views<double, datamunge_cvec_f64>(blocks);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_page_trend_test(v.data(), v.size(), r);
  });
}

HypothesisTestResult cochran_q_test(const std::vector<std::vector<int>>& blocks) {
  const auto v = views<int, datamunge_cvec_i32>(blocks);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_cochran_q_test(v.data(), v.size(), r);
  });
}

HypothesisTestResult mcnemar_test(std::size_t first_only, std::size_t second_only, Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_mcnemar_test(first_only, second_only, c_alt(alternative), r);
  });
}

HypothesisTestResult mcnemar_test(const std::vector<int>& first, const std::vector<int>& second,
                                 Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_mcnemar_test_paired(first.data(), first.size(), second.data(), second.size(),
                                               c_alt(alternative), r);
  });
}

HypothesisTestResult mantel_haenszel_test(const std::vector<std::array<std::size_t, 4>>& strata, bool correct) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_mantel_haenszel_test(strata.empty() ? nullptr : strata.front().data(), strata.size(),
                                                correct ? 1 : 0, r);
  });
}

} // namespace datamunge::stats
