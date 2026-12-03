/// @file manacher.cpp
/// @brief C++ wrapper over the C Manacher producer (datamunge/algorithms/manacher.h).
#include <datamunge/algorithms/manacher.h>
#include <datamunge/algorithms/manacher.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C analysis.
ManacherAnalysis from_c(const datamunge_algorithms_ManacherAnalysis& a) {
  ManacherAnalysis out;
  out.radii.assign(a.radii, a.radii + a.radius_count);
  out.longest     = {a.longest.start, a.longest.length};
  out.best_center = a.best_center;
  out.work        = {a.work.centers,     a.work.mirror_reuses,    a.work.comparisons,
                     a.work.expansions,  a.work.frontier_updates, a.work.best_updates};
  return out;
}
/// @brief Runs the C analysis.
ManacherAnalysis analyze(const std::string& s) {
  struct Owner {
    datamunge_algorithms_ManacherAnalysis a{};
    ~Owner() { datamunge_algorithms_ManacherAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_manacher_analyze(s.data(), s.size(), &o.a));
  return from_c(o.a);
}
} // namespace
PalindromeResult longest_palindrome(const std::string& s) {
  return analyze(s).longest;
}
std::vector<std::size_t> palindrome_radii(const std::string& s) {
  return analyze(s).radii;
}
ManacherAnalysis manacher_analyze(const std::string& s) {
  return analyze(s);
}
ManacherTrace manacher_trace(const std::string& s, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_ManacherTrace t{};
    ~Owner() { datamunge_algorithms_ManacherTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_manacher_trace(s.data(), s.size(), max_entries, &o.t));
  const auto&   c = o.t;
  ManacherTrace t;
  t.input.assign(c.input, c.input_size);
  t.symbols.assign(c.symbols, c.symbols + c.symbol_count);
  t.centers.reserve(c.center_count);
  for (std::size_t k = 0; k < c.center_count; ++k) {
    const auto& x = c.centers[k];
    t.centers.push_back({x.index, x.center_before, x.right_before, x.reused, x.mirror, x.mirror_radius,
                         x.bound, x.initial, x.final_radius, x.frontier_updated, x.center_after,
                         x.right_after, x.new_best});
  }
  t.comparisons.reserve(c.comparison_count);
  for (std::size_t k = 0; k < c.comparison_count; ++k) {
    const auto& x = c.comparisons[k];
    t.comparisons.push_back({x.center, x.radius, x.left, x.right, x.left_symbol, x.right_symbol, x.equal});
  }
  t.analysis         = from_c(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
std::string manacher_symbol_label(int symbol) {
  char buffer[16];
  base::check(datamunge_algorithms_manacher_symbol_label(symbol, buffer, sizeof buffer));
  return buffer;
}
} // namespace datamunge::algorithms
