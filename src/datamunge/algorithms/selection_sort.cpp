/// @file selection_sort.cpp
/// @brief C++ wrappers over the C suffix-minimum selection sort and seeded study (selection_sort.h).
#include <datamunge/algorithms/selection_sort.h>
#include <datamunge/algorithms/selection_sort.hpp>
#include <datamunge/base/bridge.hpp>

#include <utility>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Sort through C and convert the owned result.
SelectionSortRun sort(std::vector<int> values, const SelectionSortOptions& o, bool capture) {
  datamunge_algorithms_SelectionSortRun c{};
  base::check(datamunge_algorithms_selection_sort_run(
      values.data(), values.size(), {o.max_keys, o.max_comparisons, o.max_trace_entries}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SelectionSortRun* r;
    ~Free() { datamunge_algorithms_SelectionSortRun_free(r); }
  } guard{&c};
  SelectionSortRun out;
  out.values      = std::move(values);
  out.comparisons = c.comparisons;
  out.swaps       = c.swaps;
  out.steps.reserve(c.steps_size);
  for (std::size_t i = 0; i < c.steps_size; ++i) {
    const auto& s     = c.steps[i];
    const int*  after = c.afters + i * c.size;
    out.steps.push_back(
        {s.position, s.minimum_index, s.minimum, s.swapped, s.comparisons, std::vector<int>(after, after + c.size)});
  }
  return out;
}
} // namespace
SelectionSortRun selection_sort_run(std::vector<int> v, const SelectionSortOptions& o) {
  return sort(std::move(v), o, false);
}
SelectionSortRun selection_sort_trace(std::vector<int> v, const SelectionSortOptions& o) {
  return sort(std::move(v), o, true);
}
std::vector<int> selection_sort(std::vector<int> v) {
  return selection_sort_run(std::move(v)).values;
}
std::vector<std::vector<int>> selection_sort_example_arrays() {
  std::vector<int> flat(DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_TOTAL);
  datamunge_algorithms_selection_sort_example_arrays(flat.data());
  std::vector<std::vector<int>> out;
  std::size_t                   offset = 0;
  for (int n = 5; n <= 200; n += 5) {
    out.emplace_back(flat.begin() + offset, flat.begin() + offset + n);
    offset += n;
  }
  return out;
}
} // namespace datamunge::algorithms
