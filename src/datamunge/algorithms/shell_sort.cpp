/// @file shell_sort.cpp
/// @brief C++ wrappers over the C Shell and insertion sort work producer (shell_sort.h).
#include <datamunge/algorithms/shell_sort.h>
#include <datamunge/algorithms/shell_sort.hpp>
#include <datamunge/base/bridge.hpp>

#include <utility>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Sort through C and convert the owned result.
ShellSortRun run(std::vector<int> a, const ShellSortOptions& o, bool trace, bool insertion) {
  datamunge_algorithms_ShellSortRun c{};
  base::check(datamunge_algorithms_shell_sort_run(
      a.data(), a.size(), {o.max_keys, o.max_comparisons, o.max_history_values}, trace ? 1 : 0, insertion ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_ShellSortRun* r;
    ~Free() { datamunge_algorithms_ShellSortRun_free(r); }
  } guard{&c};
  ShellSortRun r;
  r.values      = std::move(a);
  r.comparisons = c.comparisons;
  r.shifts      = c.shifts;
  r.passes.reserve(c.passes_size);
  for (std::size_t i = 0; i < c.passes_size; ++i) {
    const int* after = c.afters + i * c.size;
    r.passes.push_back(
        {c.passes[i].gap, c.passes[i].comparisons, c.passes[i].shifts, std::vector<int>(after, after + c.size)});
  }
  return r;
}
} // namespace
ShellSortRun shell_sort_run(std::vector<int> a, const ShellSortOptions& o) {
  return run(std::move(a), o, false, false);
}
ShellSortRun shell_sort_trace(std::vector<int> a, const ShellSortOptions& o) {
  return run(std::move(a), o, true, false);
}
ShellSortRun insertion_sort_work(std::vector<int> a, const ShellSortOptions& o) {
  return run(std::move(a), o, false, true);
}
std::vector<int> shell_sort(std::vector<int> a) {
  return shell_sort_run(std::move(a)).values;
}
std::vector<std::vector<int>> shell_sort_example_arrays() {
  std::vector<int> flat(DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_TOTAL);
  datamunge_algorithms_shell_sort_example_arrays(flat.data());
  std::vector<std::vector<int>> out;
  std::size_t                   offset = 0;
  for (int n = 10; n <= 400; n += 10) {
    out.emplace_back(flat.begin() + offset, flat.begin() + offset + n);
    offset += n;
  }
  return out;
}
} // namespace datamunge::algorithms
