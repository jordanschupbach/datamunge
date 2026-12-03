/// @file quicksort.cpp
/// @brief C++ API over the C quicksort (datamunge/algorithms/quicksort.h).
#include <datamunge/algorithms/quicksort.h>
#include <datamunge/algorithms/quicksort.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical sorting implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer on @p a and converts its counters and history.
/// @param a Keys sorted in place.
/// @param o Policies.
/// @param capture Retain actual snapshots.
/// @return Counters and optional history; sorted values remain in a.
QuicksortResult solve(std::vector<std::int64_t>& a, const QuicksortOptions& o, bool capture) {
  const datamunge_algorithms_QuicksortOptions c{o.max_operations, o.max_trace_entries};
  datamunge_algorithms_QuicksortResult        r{};
  base::check(datamunge_algorithms_quicksort_sort(a.data(), a.size(), &c, capture, &r));
  struct Owner {
    datamunge_algorithms_QuicksortResult* p;
    ~Owner() { datamunge_algorithms_QuicksortResult_free(p); }
  } owner{&r};
  QuicksortResult out;
  out.steps.reserve(r.step_count);
  for (std::size_t i = 0; i < r.step_count; ++i) {
    const auto& s = r.steps[i];
    const auto* v = r.step_values + s.values_offset;
    out.steps.push_back({s.lo, s.hi, s.pivot_index, s.depth, s.insertion,
                         std::vector<std::int64_t>(v, v + (s.hi - s.lo))});
  }
  out.comparisons = r.comparisons;
  out.swaps       = r.swaps;
  out.writes      = r.writes;
  out.operations  = r.operations;
  out.partitions  = r.partitions;
  out.max_depth   = r.max_depth;
  return out;
}
} // namespace
QuicksortResult quicksort_run(std::vector<std::int64_t> a, const QuicksortOptions& o) {
  auto r   = solve(a, o, false);
  r.values = std::move(a);
  return r;
}
QuicksortResult quicksort_trace(std::vector<std::int64_t> a, const QuicksortOptions& o) {
  auto r   = solve(a, o, true);
  r.values = std::move(a);
  return r;
}
void quicksort(std::vector<std::int64_t>& a, std::uint64_t& comparisons) {
  comparisons = 0;
  std::uint64_t c = 0;
  base::check(datamunge_algorithms_quicksort(a.data(), a.size(), &c));
  comparisons = c;
}
void quicksort(std::vector<std::int64_t>& a) {
  std::uint64_t ignored;
  quicksort(a, ignored);
}
std::vector<QuicksortScaling>
quicksort_scaling(const std::vector<std::size_t>& sizes, std::uint64_t seed, std::size_t max_keys) {
  std::vector<datamunge_algorithms_QuicksortScaling> rows(sizes.size());
  base::check(datamunge_algorithms_quicksort_scaling(sizes.data(), sizes.size(), seed, max_keys, rows.data()));
  std::vector<QuicksortScaling> out;
  out.reserve(rows.size());
  for (const auto& r : rows)
    out.push_back({r.size, r.comparisons, r.reference});
  return out;
}
} // namespace datamunge::algorithms
