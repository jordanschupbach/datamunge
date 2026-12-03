/// @file pigeonhole_sort.cpp
/// @brief C++ API over the C pigeonhole sort (datamunge/algorithms/pigeonhole_sort.h).
#include <datamunge/algorithms/pigeonhole_sort.h>
#include <datamunge/algorithms/pigeonhole_sort.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C counts and the sorted values into a C++ run.
/// @param c The C counts.
/// @param sorted The sorted values (moved).
/// @return The C++ run.
PigeonholeRun to_run(const datamunge_algorithms_PigeonholeRun& c, std::vector<int>&& sorted) {
  PigeonholeRun r;
  r.sorted        = std::move(sorted);
  r.has_range     = c.has_range;
  r.minimum       = c.minimum;
  r.maximum       = c.maximum;
  r.holes         = c.holes;
  r.placements    = c.placements;
  r.scanned_holes = c.scanned_holes;
  r.emitted       = c.emitted;
  return r;
}
} // namespace
std::vector<int> pigeonhole_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_pigeonhole_sort(a.data(), a.size(), {1000000, 1000000}, nullptr));
  return a;
}
PigeonholeRun pigeonhole_sort_run(std::vector<int> a, PigeonholeOptions options) {
  datamunge_algorithms_PigeonholeRun c{};
  base::check(datamunge_algorithms_pigeonhole_sort(a.data(), a.size(), {options.max_holes, options.max_trace_entries},
                                                   &c));
  return to_run(c, std::move(a));
}
PigeonholeTrace pigeonhole_sort_trace(std::vector<int> a, PigeonholeOptions options) {
  datamunge_algorithms_PigeonholeTrace c{};
  base::check(datamunge_algorithms_pigeonhole_sort_trace(a.data(), a.size(),
                                                         {options.max_holes, options.max_trace_entries}, &c));
  struct Owner {
    datamunge_algorithms_PigeonholeTrace* p;
    ~Owner() { datamunge_algorithms_PigeonholeTrace_free(p); }
  } owner{&c};
  PigeonholeTrace t;
  t.run = to_run(c.run, std::move(a));
  t.placements.reserve(c.placement_count);
  for (std::size_t i = 0; i < c.placement_count; ++i) {
    const auto& p = c.placements[i];
    t.placements.push_back({p.input_index, p.value, p.hole, p.count_after});
  }
  t.occupancies.assign(c.occupancies, c.occupancies + c.occupancy_count);
  return t;
}
} // namespace datamunge::algorithms
