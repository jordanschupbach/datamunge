/// @file longest_common_substring.cpp
/// @brief C++ wrapper over the C longest common substring (datamunge/algorithms/longest_common_substring.h).
#include <datamunge/algorithms/longest_common_substring.h>
#include <datamunge/algorithms/longest_common_substring.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C analysis.
LCSubstringAnalysis from_c(const datamunge_algorithms_LCSubstringAnalysis& a) {
  LCSubstringAnalysis r;
  r.sequence.assign(a.sequence, a.sequence + a.length);
  r.a_start = a.a_start;
  r.b_start = a.b_start;
  r.length  = a.length;
  r.work    = {a.work.cells, a.work.matches, a.work.resets, a.work.records};
  return r;
}
/// @brief Runs the C analysis.
LCSubstringAnalysis analyze(const std::vector<int>& a, const std::vector<int>& b) {
  struct Owner {
    datamunge_algorithms_LCSubstringAnalysis a{};
    ~Owner() { datamunge_algorithms_LCSubstringAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lcsubstring_analyze(a.data(), a.size(), b.data(), b.size(), &o.a));
  return from_c(o.a);
}
} // namespace
std::vector<int> longest_common_substring(const std::vector<int>& a, const std::vector<int>& b) {
  return analyze(a, b).sequence;
}
LCSubstringAnalysis lcsubstring_analyze(const std::vector<int>& a, const std::vector<int>& b) {
  return analyze(a, b);
}
LCSubstringTrace
lcsubstring_trace(const std::vector<int>& a, const std::vector<int>& b, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_LCSubstringTrace t{};
    ~Owner() { datamunge_algorithms_LCSubstringTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_lcsubstring_trace(
      a.data(), a.size(), b.data(), b.size(), max_entries, &o.t));
  const auto&      c = o.t;
  LCSubstringTrace t;
  t.a.assign(c.a, c.a + c.a_count);
  t.b.assign(c.b, c.b + c.b_count);
  t.rows.reserve(c.row_count);
  for (std::size_t r = 0; r < c.row_count; ++r)
    t.rows.emplace_back(c.rows + r * c.row_size, c.rows + (r + 1) * c.row_size);
  t.cells.reserve(c.cell_count);
  for (std::size_t k = 0; k < c.cell_count; ++k) {
    const auto& x = c.cells[k];
    t.cells.push_back({x.i, x.j, x.equal, x.diagonal, x.value, x.new_best});
  }
  t.analysis         = from_c(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<int> lcsubstring_bytes(const std::string& text) {
  std::vector<int> out(text.size());
  datamunge_algorithms_lcsubstring_bytes(text.data(), text.size(), out.data());
  return out;
}
} // namespace datamunge::algorithms
