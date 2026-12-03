/// @file lcs.cpp
/// @brief C++ API over the C LCS kernel (datamunge/algorithms/lcs.h).
#include <datamunge/algorithms/lcs.h>
#include <datamunge/algorithms/lcs.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
LCSAnalysis convert(const datamunge_algorithms_LCSAnalysis& a) {
  LCSAnalysis out;
  out.sequence.assign(a.sequence, a.sequence + a.length);
  out.work = {a.work.cells, a.work.traceback_steps, a.work.matches};
  return out;
}
} // namespace
std::vector<int> longest_common_subsequence(const std::vector<int>& a, const std::vector<int>& b) {
  return lcs_analyze(a, b).sequence;
}
LCSAnalysis lcs_analyze(const std::vector<int>& a, const std::vector<int>& b) {
  datamunge_algorithms_LCSAnalysis r{};
  base::check(datamunge_algorithms_lcs_analyze(a.data(), a.size(), b.data(), b.size(), &r));
  struct Owner {
    datamunge_algorithms_LCSAnalysis* p;
    ~Owner() { datamunge_algorithms_LCSAnalysis_free(p); }
  } owner{&r};
  return convert(r);
}
LCSTrace lcs_trace(const std::vector<int>& a, const std::vector<int>& b, std::size_t max_entries) {
  datamunge_algorithms_LCSTrace t{};
  base::check(datamunge_algorithms_lcs_trace(a.data(), a.size(), b.data(), b.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LCSTrace* p;
    ~Owner() { datamunge_algorithms_LCSTrace_free(p); }
  } owner{&t};
  LCSTrace out;
  out.a = a;
  out.b = b;
  out.table.reserve(t.rows);
  for (std::size_t i = 0; i < t.rows; ++i)
    out.table.emplace_back(t.table + i * t.cols, t.table + (i + 1) * t.cols);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i)
    out.steps.push_back({t.steps[i].i, t.steps[i].j, static_cast<LCSMove>(t.steps[i].move)});
  out.analysis         = convert(t.analysis);
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
