/// @file table_symmetry.cpp
/// @brief C++ wrappers over the native stratified and matched-table tests.
#include <datamunge/stats/table_symmetry.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/table_symmetry.h>

namespace datamunge::stats {
/// @brief Borrowed row views and conversion of C results.
namespace {

/// @brief Borrows each count row and converts the owned C result to its C++ counterpart.
template <class Table, class Test>
HypothesisTestResult run_test(const Table& table, Test test) {
  std::vector<datamunge_cvec_sz> rows;
  rows.reserve(table.size());
  for (const auto& row : table) rows.push_back(datamunge_cvec_sz_of(row.data(), row.size()));
  auto result = datamunge_stats_HypothesisTestResult_init();
  const base::Handle<datamunge_stats_HypothesisTestResult, datamunge_stats_HypothesisTestResult_clear> guard(&result);
  base::check(test(rows.data(), rows.size(), &result));
  HypothesisTestResult out;
  out.statistic = result.statistic;
  out.parameter1 = result.parameter1;
  out.p_value = result.p_value;
  out.estimate1 = result.estimate1;
  out.method = result.method;
  return out;
}

} // namespace

HypothesisTestResult breslow_day_test(const std::vector<std::array<std::size_t, 4>>& strata, bool tarone) {
  return run_test(strata, [tarone](const auto* rows, auto n, auto* result) {
    return datamunge_stats_breslow_day_test(rows, n, tarone, result);
  });
}

HypothesisTestResult stuart_maxwell_test(const std::vector<std::vector<std::size_t>>& table) {
  return run_test(table, datamunge_stats_stuart_maxwell_test);
}

HypothesisTestResult bowker_test(const std::vector<std::vector<std::size_t>>& table) {
  return run_test(table, datamunge_stats_bowker_test);
}

} // namespace datamunge::stats
