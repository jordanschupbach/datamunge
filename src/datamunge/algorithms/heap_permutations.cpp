/// @file heap_permutations.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/heap_permutations.h).
#include <datamunge/algorithms/heap_permutations.h>
#include <datamunge/algorithms/heap_permutations.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
datamunge_algorithms_HeapPermutationOptions c_options(const HeapPermutationOptions& o) {
  return {o.max_permutations, o.max_values, o.max_trace_entries};
}
HeapPermutationRun take(datamunge_algorithms_HeapPermutationRun& c) {
  HeapPermutationRun r;
  r.permutations.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i)
    r.permutations.emplace_back(c.values + i * c.width, c.values + (i + 1) * c.width);
  r.work.recursive_calls = c.work.recursive_calls;
  r.work.emissions       = c.work.emissions;
  r.work.swaps           = c.work.swaps;
  r.work.even_swaps      = c.work.even_swaps;
  r.work.odd_swaps       = c.work.odd_swaps;
  r.work.copied_values   = c.work.copied_values;
  datamunge_algorithms_HeapPermutationRun_free(&c);
  return r;
}
} // namespace
HeapPermutationSize heap_permutation_size(std::size_t n) {
  datamunge_algorithms_HeapPermutationSize c{};
  base::check(datamunge_algorithms_heap_permutation_size(n, &c));
  HeapPermutationSize s;
  s.permutations    = c.permutations;
  s.copied_values   = c.copied_values;
  s.recursive_calls = c.recursive_calls;
  return s;
}
std::vector<std::vector<int>> heap_permutations(const std::vector<int>& items) {
  return heap_permutations_run(items, {0, 0, 0}).permutations;
}
HeapPermutationRun heap_permutations_run(
    const std::vector<int>& items,
    HeapPermutationOptions  options) {
  datamunge_algorithms_HeapPermutationRun c{};
  base::check(datamunge_algorithms_heap_permutations_run(items.data(), items.size(), c_options(options), &c));
  return take(c);
}
HeapPermutationTrace heap_permutations_trace(
    const std::vector<int>& items,
    HeapPermutationOptions  options) {
  datamunge_algorithms_HeapPermutationTrace c{};
  base::check(datamunge_algorithms_heap_permutations_trace(items.data(), items.size(), c_options(options), &c));
  HeapPermutationTrace t;
  t.swaps.reserve(c.swap_count);
  for (std::size_t i = 0; i < c.swap_count; ++i) {
    const auto& s = c.swaps[i];
    t.swaps.push_back({s.output_index, s.prefix_size, s.block, s.left, s.right, s.left_value, s.right_value});
  }
  t.run = take(c.run);
  datamunge_algorithms_HeapPermutationTrace_free(&c);
  return t;
}
} // namespace datamunge::algorithms
