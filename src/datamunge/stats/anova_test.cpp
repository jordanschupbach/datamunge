/// @file anova_test.cpp
/// @brief C++ wrappers over the C API in anova_test.h.
#include <datamunge/stats/anova_test.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/anova_test.h>

#include <cstddef>
#include <string>

namespace datamunge::stats {

static_assert(sizeof(GamesHowellComparison) == sizeof(datamunge_stats_GamesHowellComparison));
static_assert(offsetof(GamesHowellComparison, group1) == offsetof(datamunge_stats_GamesHowellComparison, group1));
static_assert(offsetof(GamesHowellComparison, group2) == offsetof(datamunge_stats_GamesHowellComparison, group2));
static_assert(offsetof(GamesHowellComparison, difference) ==
              offsetof(datamunge_stats_GamesHowellComparison, difference));
static_assert(offsetof(GamesHowellComparison, degrees_of_freedom) ==
              offsetof(datamunge_stats_GamesHowellComparison, degrees_of_freedom));
static_assert(offsetof(GamesHowellComparison, lower) == offsetof(datamunge_stats_GamesHowellComparison, lower));
static_assert(offsetof(GamesHowellComparison, upper) == offsetof(datamunge_stats_GamesHowellComparison, upper));
static_assert(offsetof(GamesHowellComparison, p_adjusted) ==
              offsetof(datamunge_stats_GamesHowellComparison, p_adjusted));
static_assert(sizeof(DunnComparison) == sizeof(datamunge_stats_DunnComparison));
static_assert(offsetof(DunnComparison, group1) == offsetof(datamunge_stats_DunnComparison, group1));
static_assert(offsetof(DunnComparison, group2) == offsetof(datamunge_stats_DunnComparison, group2));
static_assert(offsetof(DunnComparison, rank_difference) == offsetof(datamunge_stats_DunnComparison, rank_difference));
static_assert(offsetof(DunnComparison, statistic) == offsetof(datamunge_stats_DunnComparison, statistic));
static_assert(offsetof(DunnComparison, p_value) == offsetof(datamunge_stats_DunnComparison, p_value));
static_assert(offsetof(DunnComparison, p_adjusted) == offsetof(datamunge_stats_DunnComparison, p_adjusted));

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief Signature shared by the C tests returning a HypothesisTestResult.
using CTest = datamunge_status (*)(const double*, std::size_t, const std::size_t*, std::size_t,
                                   datamunge_stats_HypothesisTestResult*);

/// @brief Owned C++ result from the C record (which is released).
HypothesisTestResult from_c(datamunge_stats_HypothesisTestResult& r) {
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

/// @brief Runs one C test on the concatenated values and group sizes.
HypothesisTestResult run(CTest test, const std::vector<double>& values, const std::vector<std::size_t>& group_sizes) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(test(values.data(), values.size(), group_sizes.data(), group_sizes.size(), &r));
  return from_c(r);
}

/// @brief Copies a library-allocated C array of layout-identical rows and releases it.
template <typename Row, typename CRow>
std::vector<Row> take_rows(CRow* rows, std::size_t n) {
  struct Release {
    CRow* p;
    ~Release() { datamunge_free(p); }
  } release{rows};
  const auto* first = reinterpret_cast<const Row*>(rows);
  return std::vector<Row>(first, first + n);
}

} // namespace

HypothesisTestResult welch_anova(const std::vector<double>& values,
                               const std::vector<std::size_t>& group_sizes) {
  return run(datamunge_stats_welch_anova, values, group_sizes);
}

std::vector<GamesHowellComparison> games_howell(const std::vector<double>& values,
                                              const std::vector<std::size_t>& group_sizes,
                                              double confidence_level) {
  datamunge_stats_GamesHowellComparison* rows = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_games_howell(values.data(), values.size(), group_sizes.data(), group_sizes.size(),
                                           confidence_level, &rows, &n));
  return take_rows<GamesHowellComparison>(rows, n);
}

HypothesisTestResult levene_test(const std::vector<double>& values,
                                const std::vector<std::size_t>& group_sizes, bool median_center) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(datamunge_stats_levene_test(values.data(), values.size(), group_sizes.data(), group_sizes.size(),
                                          median_center ? 1 : 0, &r));
  return from_c(r);
}

HypothesisTestResult bartlett_test(const std::vector<double>& values,
                                  const std::vector<std::size_t>& group_sizes) {
  return run(datamunge_stats_bartlett_test, values, group_sizes);
}

HypothesisTestResult fligner_killeen_test(const std::vector<double>& values,
                                         const std::vector<std::size_t>& group_sizes) {
  return run(datamunge_stats_fligner_killeen_test, values, group_sizes);
}

HypothesisTestResult one_way_anova(
    const std::vector<double>&      values,
    const std::vector<std::size_t>& group_sizes) {
  return run(datamunge_stats_one_way_anova, values, group_sizes);
}

HypothesisTestResult kruskal_wallis_test(
    const std::vector<double>&      values,
    const std::vector<std::size_t>& group_sizes) {
  return run(datamunge_stats_kruskal_wallis_test, values, group_sizes);
}

std::vector<DunnComparison> dunn_test(const std::vector<double>& values,
                                      const std::vector<std::size_t>& group_sizes,
                                      PAdjustMethod adjustment) {
  datamunge_stats_DunnComparison* rows = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_dunn_test(values.data(), values.size(), group_sizes.data(), group_sizes.size(),
                                        static_cast<datamunge_stats_PAdjustMethod>(adjustment), &rows, &n));
  return take_rows<DunnComparison>(rows, n);
}

} // namespace datamunge::stats
