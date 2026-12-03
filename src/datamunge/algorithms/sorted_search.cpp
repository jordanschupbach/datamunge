/// @file sorted_search.cpp
/// @brief C++ API over the C Fibonacci and Eytzinger search kernels (datamunge/algorithms/sorted_search.h).
#include <datamunge/algorithms/sorted_search.h>
#include <datamunge/algorithms/sorted_search.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

// The C record ceilings reproduce std::vector::max_size() of the C++ records.
static_assert(sizeof(datamunge_algorithms_FibonacciSearchProbe) == sizeof(FibonacciSearchProbe));
static_assert(sizeof(datamunge_algorithms_EytzingerProbe) == sizeof(EytzingerProbe));
static_assert(sizeof(datamunge_algorithms_EytzingerPlacement) == sizeof(EytzingerPlacement));

namespace {
/// @brief Converts a C search result.
SearchResult convert(const datamunge_algorithms_SearchResult& r) {
  return {r.found, r.index, r.probes};
}
/// @brief Converts a C schedule.
FibonacciSearchSchedule convert(const datamunge_algorithms_FibonacciSearchSchedule& s) {
  return {s.length, s.small, s.middle, s.large, s.growth_steps};
}
/// @brief Converts a C outcome.
FibonacciSearchOutcome convert(const datamunge_algorithms_FibonacciSearchOutcome& o) {
  return {convert(o.result), convert(o.schedule), o.comparisons, o.transitions};
}
} // namespace

FibonacciSearchSchedule fibonacci_search_schedule(std::size_t n) {
  datamunge_algorithms_FibonacciSearchSchedule s{};
  base::check(datamunge_algorithms_fibonacci_search_schedule(n, &s));
  return convert(s);
}
SearchResult fibonacci_search(const std::vector<int>& a, int key) {
  return fibonacci_search_work(a, key).result;
}
FibonacciSearchOutcome fibonacci_search_work(const std::vector<int>& a, int key) {
  datamunge_algorithms_FibonacciSearchOutcome o{};
  base::check(datamunge_algorithms_fibonacci_search_work(a.data(), a.size(), key, &o));
  return convert(o);
}
FibonacciSearchTrace
fibonacci_search_trace(const std::vector<int>& a, int key, std::size_t max_entries) {
  datamunge_algorithms_FibonacciSearchTrace t{};
  base::check(datamunge_algorithms_fibonacci_search_trace(a.data(), a.size(), key, max_entries, &t));
  struct Owner {
    datamunge_algorithms_FibonacciSearchTrace* p;
    ~Owner() { datamunge_algorithms_FibonacciSearchTrace_free(p); }
  } owner{&t};
  FibonacciSearchTrace trace;
  trace.key     = t.key;
  trace.outcome = convert(t.outcome);
  trace.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i) {
    const auto& p = t.probes[i];
    trace.probes.push_back({p.small_before, p.middle_before, p.large_before, p.offset_before, p.index, p.value,
                            p.decision, p.comparisons, p.final_check, p.small_after, p.middle_after, p.large_after,
                            p.offset_after});
  }
  trace.captured_entries = t.captured_entries;
  return trace;
}

std::vector<int> eytzinger_layout(const std::vector<int>& sorted) {
  std::vector<int> out(sorted.size());
  base::check(datamunge_algorithms_eytzinger_layout(sorted.data(), sorted.size(), out.data()));
  return out;
}
SearchResult eytzinger_search(const std::vector<int>& layout, int key) {
  datamunge_algorithms_SearchResult r{};
  base::check(datamunge_algorithms_eytzinger_search(layout.data(), layout.size(), key, &r));
  return convert(r);
}
EytzingerLayoutTrace eytzinger_layout_trace(
    const std::vector<int>& sorted,
    std::size_t             max_entries) {
  datamunge_algorithms_EytzingerLayoutTrace t{};
  base::check(datamunge_algorithms_eytzinger_layout_trace(sorted.data(), sorted.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_EytzingerLayoutTrace* p;
    ~Owner() { datamunge_algorithms_EytzingerLayoutTrace_free(p); }
  } owner{&t};
  EytzingerLayoutTrace trace;
  trace.layout.assign(t.layout, t.layout + t.size);
  trace.placements.reserve(t.size);
  for (std::size_t i = 0; i < t.size; ++i)
    trace.placements.push_back({t.placements[i].sorted_index, t.placements[i].layout_index, t.placements[i].value});
  trace.captured_entries = t.captured_entries;
  return trace;
}
EytzingerSearchTrace
eytzinger_search_trace(const std::vector<int>& layout, int key, std::size_t max_entries) {
  datamunge_algorithms_EytzingerSearchTrace t{};
  base::check(datamunge_algorithms_eytzinger_search_trace(layout.data(), layout.size(), key, max_entries, &t));
  struct Owner {
    datamunge_algorithms_EytzingerSearchTrace* p;
    ~Owner() { datamunge_algorithms_EytzingerSearchTrace_free(p); }
  } owner{&t};
  EytzingerSearchTrace trace;
  trace.key         = t.key;
  trace.layout_size = t.layout_size;
  trace.result      = convert(t.result);
  trace.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i)
    trace.probes.push_back({t.probes[i].index, t.probes[i].value, t.probes[i].direction, t.probes[i].next_index});
  trace.captured_entries = t.captured_entries;
  return trace;
}

} // namespace datamunge::algorithms
