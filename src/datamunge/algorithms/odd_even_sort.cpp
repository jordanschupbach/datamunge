/// @file odd_even_sort.cpp
/// @brief C++ wrappers over the C odd-even transposition sort (datamunge/algorithms/odd_even_sort.h).
#include <datamunge/algorithms/odd_even_sort.h>
#include <datamunge/algorithms/odd_even_sort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C work to the C++ struct.
OddEvenSortWork convert(const datamunge_algorithms_OddEvenSortWork& w) {
  return {w.rounds, w.phases, w.comparisons, w.swaps};
}
} // namespace
std::vector<int> odd_even_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_odd_even_sort(a.data(), a.size(), nullptr, nullptr));
  return a;
}
OddEvenSortRun odd_even_sort_run(std::vector<int> a) {
  OddEvenSortRun                       r;
  datamunge_algorithms_OddEvenSortWork w{};
  r.original_indices.resize(a.size());
  base::check(datamunge_algorithms_odd_even_sort(a.data(), a.size(), r.original_indices.data(), &w));
  r.output = std::move(a);
  r.work   = convert(w);
  return r;
}
OddEvenSortTrace odd_even_sort_trace(std::vector<int> a, std::size_t max_entries) {
  OddEvenSortTrace                      t;
  datamunge_algorithms_OddEvenSortWork  w{};
  datamunge_algorithms_OddEvenSortTrace c{};
  const std::size_t                     n = a.size();
  t.input                                 = a;
  t.run.original_indices.resize(n);
  base::check(
      datamunge_algorithms_odd_even_sort_trace(a.data(), n, t.run.original_indices.data(), &w, max_entries, &c));
  struct Owner {
    datamunge_algorithms_OddEvenSortTrace* p;
    ~Owner() { datamunge_algorithms_OddEvenSortTrace_free(p); }
  } owner{&c};
  t.run.output = std::move(a);
  t.run.work   = convert(w);
  t.comparisons.reserve(c.comparison_count);
  for (std::size_t i = 0; i < c.comparison_count; ++i) {
    const auto& x = c.comparisons[i];
    t.comparisons.push_back({x.phase, x.left, x.left_value, x.right_value, x.left_id, x.right_id, x.swapped});
  }
  t.phases.reserve(c.phase_count);
  for (std::size_t k = 0; k < c.phase_count; ++k) {
    const auto&      p = c.phases[k];
    OddEvenSortPhase phase;
    phase.ordinal     = p.ordinal;
    phase.odd         = p.odd;
    phase.comparisons = p.comparisons;
    phase.swaps       = p.swaps;
    if (n) {
      phase.values.assign(c.phase_values + k * n, c.phase_values + (k + 1) * n);
      phase.original_indices.assign(c.phase_ids + k * n, c.phase_ids + (k + 1) * n);
    }
    t.phases.push_back(std::move(phase));
  }
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<int> odd_even_sort_demo_input() {
  std::vector<int> v(7);
  datamunge_algorithms_odd_even_sort_demo_input(v.data());
  return v;
}
} // namespace datamunge::algorithms
