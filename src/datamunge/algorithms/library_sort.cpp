/// @file library_sort.cpp
/// @brief C++ API over the C library-sort kernel (datamunge/algorithms/library_sort.h).
#include <datamunge/algorithms/library_sort.h>
#include <datamunge/algorithms/library_sort.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
static_assert(static_cast<int>(LibrarySortPlacement::Seed) == DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SEED);
static_assert(static_cast<int>(LibrarySortPlacement::Direct) == DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_DIRECT);
static_assert(static_cast<int>(LibrarySortPlacement::ShiftRight) ==
              DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SHIFT_RIGHT);
/// @brief Converts C work counters.
/// @param w The C counters.
/// @return The C++ counters.
LibrarySortWork convert(const datamunge_algorithms_LibrarySortWork& w) {
  return {w.capacity, w.search_iterations, w.comparisons, w.occupancy_reads, w.shift_writes, w.placements,
          w.output_slots};
}
} // namespace
std::vector<int> library_sort(std::vector<int> input) {
  return library_sort_analyze(input).values;
}
LibrarySortAnalysis library_sort_analyze(const std::vector<int>& input) {
  LibrarySortAnalysis                  out;
  datamunge_algorithms_LibrarySortWork w{};
  out.values.resize(input.size());
  base::check(datamunge_algorithms_library_sort_analyze(input.data(), input.size(), out.values.data(), &w));
  out.work = convert(w);
  return out;
}
LibrarySortTrace library_sort_trace(const std::vector<int>& input, std::size_t max_entries) {
  datamunge_algorithms_LibrarySortTrace t{};
  base::check(datamunge_algorithms_library_sort_trace(input.data(), input.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LibrarySortTrace* p;
    ~Owner() { datamunge_algorithms_LibrarySortTrace_free(p); }
  } owner{&t};
  LibrarySortTrace out;
  out.input            = input;
  out.captured_entries = t.captured_entries;
  out.analysis.values.assign(t.values, t.values + t.count);
  out.analysis.work = convert(t.work);
  out.insertions.reserve(t.insertion_count);
  for (std::size_t i = 0; i < t.insertion_count; ++i) {
    const auto& e = t.insertions[i];
    out.insertions.push_back(
        {e.input_index, e.value, e.predecessor, e.target, e.gap, static_cast<LibrarySortPlacement>(e.kind),
         e.moved});
  }
  out.shelves.reserve(t.shelf_count);
  const auto cap = t.capacity;
  for (std::size_t k = 0; k < t.shelf_count; ++k)
    out.shelves.push_back({k,
                           {t.slots + k * cap, t.slots + (k + 1) * cap},
                           {t.occupied + k * cap, t.occupied + (k + 1) * cap}});
  return out;
}
std::vector<int> library_sort_demo_input(std::size_t count, std::uint32_t seed) {
  int* v = nullptr;
  base::check(datamunge_algorithms_library_sort_demo_input(count, seed, &v));
  base::CBuffer<int> owner(v);
  return std::vector<int>(v, v + count);
}
} // namespace datamunge::algorithms
