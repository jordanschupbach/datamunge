/// @file heapsort.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/heapsort.h).
#include <datamunge/algorithms/heapsort.h>
#include <datamunge/algorithms/heapsort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
HeapSortWork work(const datamunge_algorithms_HeapSortWork& c) {
  HeapSortWork w;
  w.sift_calls      = c.sift_calls;
  w.sift_visits     = c.sift_visits;
  w.key_comparisons = c.key_comparisons;
  w.sift_swaps      = c.sift_swaps;
  w.root_swaps      = c.root_swaps;
  return w;
}
HeapSortRun take(const datamunge_algorithms_HeapSortRun& c) {
  HeapSortRun r;
  r.data.assign(c.data, c.data + c.size);
  r.build      = work(c.build);
  r.extraction = work(c.extraction);
  return r;
}
datamunge_algorithms_HeapSortOptions c_options(const HeapSortOptions& o) { return {o.max_values, o.max_trace_entries}; }
} // namespace
void build_max_heap(std::vector<std::int64_t>& data) {
  datamunge_algorithms_build_max_heap(data.data(), data.size());
}
bool is_max_heap(const std::vector<std::int64_t>& data) {
  return datamunge_algorithms_is_max_heap(data.data(), data.size()) != 0;
}
void heapsort(std::vector<std::int64_t>& data) {
  datamunge_algorithms_heapsort(data.data(), data.size());
}
HeapSortRun heapsort_run(const std::vector<std::int64_t>& data, HeapSortOptions options) {
  datamunge_algorithms_HeapSortRun c{};
  base::check(datamunge_algorithms_heapsort_run(data.data(), data.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HeapSortRun, datamunge_algorithms_HeapSortRun_free> owned(&c);
  return take(c);
}
HeapSortTrace heapsort_trace(const std::vector<std::int64_t>& data, HeapSortOptions options) {
  datamunge_algorithms_HeapSortTrace c{};
  base::check(datamunge_algorithms_heapsort_trace(data.data(), data.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HeapSortTrace, datamunge_algorithms_HeapSortTrace_free> owned(&c);
  HeapSortTrace t;
  t.run = take(c.run);
  const std::size_t n = c.run.size;
  t.states.reserve(c.state_count);
  for (std::size_t k = 0; k < c.state_count; ++k) {
    const auto& s = c.states[k];
    const std::int64_t* row = c.state_values ? c.state_values + k * n : nullptr;
    t.states.push_back({static_cast<HeapSortPhase>(s.phase), s.heap_size, s.swaps_done,
                        std::vector<std::int64_t>(row, row ? row + n : nullptr)});
  }
  t.swaps.reserve(c.swap_count);
  for (std::size_t k = 0; k < c.swap_count; ++k) {
    const auto& s = c.swaps[k];
    t.swaps.push_back({static_cast<HeapSortPhase>(s.phase), s.heap_size, s.left, s.right, s.left_before,
                       s.right_before, s.root_parking != 0});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
