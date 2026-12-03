/// @file insertion_sort.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/insertion_sort.h).
#include <datamunge/algorithms/insertion_sort.h>
#include <datamunge/algorithms/insertion_sort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
datamunge_algorithms_InsertionSortOptions c_options(const InsertionSortOptions& o) {
  return {o.max_elements, o.max_history_entries};
}
InsertionSortRun take(const datamunge_algorithms_InsertionSortRun& c) {
  InsertionSortRun r;
  r.values.assign(c.values, c.values + c.size);
  r.identities.assign(c.identities, c.identities + c.size);
  r.work.comparisons = c.work.comparisons;
  r.work.shifts      = c.work.shifts;
  r.work.placements  = c.work.placements;
  return r;
}
} // namespace
std::vector<int> insertion_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_insertion_sort(a.data(), a.size()));
  return a;
}
InsertionSortRun insertion_sort_run(const std::vector<int>& a, InsertionSortOptions options) {
  datamunge_algorithms_InsertionSortRun c{};
  base::check(datamunge_algorithms_insertion_sort_run(a.data(), a.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_InsertionSortRun, datamunge_algorithms_InsertionSortRun_free> owned(&c);
  return take(c);
}
InsertionSortTrace insertion_sort_trace(const std::vector<int>& a, InsertionSortOptions options) {
  datamunge_algorithms_InsertionSortTrace c{};
  base::check(datamunge_algorithms_insertion_sort_trace(a.data(), a.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_InsertionSortTrace, datamunge_algorithms_InsertionSortTrace_free> owned(&c);
  InsertionSortTrace t;
  t.run = take(c.run);
  const std::size_t n = c.run.size;
  t.original.assign(c.original, c.original + n);
  t.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    t.steps.push_back({s.index, s.key, s.key_identity, s.destination, s.comparisons, s.shifts,
                       std::vector<int>(c.step_values + k * n, c.step_values + (k + 1) * n),
                       std::vector<std::size_t>(c.step_identities + k * n, c.step_identities + (k + 1) * n)});
  }
  return t;
}
} // namespace datamunge::algorithms
