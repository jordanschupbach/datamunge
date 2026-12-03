/// @file shortest_common_supersequence.cpp
/// @brief C++ wrappers over the C LCS-table supersequence producer (shortest_common_supersequence.h).
#include <datamunge/algorithms/shortest_common_supersequence.h>
#include <datamunge/algorithms/shortest_common_supersequence.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical shortest-supersequence implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert the owned result.
SCSRun
solve(const std::vector<int>& a, const std::vector<int>& b, const SCSOptions& o, bool capture) {
  datamunge_algorithms_SCSRun c{};
  base::check(datamunge_algorithms_shortest_common_supersequence_run(
      a.data(), a.size(), b.data(), b.size(), {o.max_length, o.max_cells, o.max_trace_entries}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SCSRun* r;
    ~Free() { datamunge_algorithms_SCSRun_free(r); }
  } guard{&c};
  SCSRun out;
  out.sequence.assign(c.sequence, c.sequence + c.sequence_size);
  out.lcs_length        = c.lcs_length;
  out.equality_tests    = c.equality_tests;
  out.score_comparisons = c.score_comparisons;
  if (capture) {
    out.first  = a;
    out.second = b;
    out.table.reserve(c.table_rows);
    for (std::size_t i = 0; i < c.table_rows; ++i)
      out.table.emplace_back(c.table + i * c.table_cols, c.table + (i + 1) * c.table_cols);
    out.steps.reserve(c.steps_size);
    for (std::size_t i = 0; i < c.steps_size; ++i) {
      const auto& s = c.steps[i];
      out.steps.push_back({s.first_size, s.second_size, static_cast<SCSChoice>(s.choice), s.value});
    }
  }
  return out;
}
} // namespace
SCSRun shortest_common_supersequence_run(
    const std::vector<int>& a,
    const std::vector<int>& b,
    const SCSOptions&       o) {
  return solve(a, b, o, false);
}
SCSRun shortest_common_supersequence_trace(
    const std::vector<int>& a,
    const std::vector<int>& b,
    const SCSOptions&       o) {
  return solve(a, b, o, true);
}
std::vector<int> shortest_common_supersequence(
    const std::vector<int>& a,
    const std::vector<int>& b) {
  return solve(a, b, {}, false).sequence;
}
} // namespace datamunge::algorithms
