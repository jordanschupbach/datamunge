/// @file quickselect.cpp
/// @brief C++ API over the C quickselect (datamunge/algorithms/quickselect.h).
#include <datamunge/algorithms/quickselect.h>
#include <datamunge/algorithms/quickselect.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical selection implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer and converts its result.
/// @param data Keys.
/// @param k Rank.
/// @param o Policies.
/// @param capture Whether to record partitions.
/// @return The C++ result.
QuickselectResult solve(const std::vector<std::int64_t>& data, std::size_t k, const QuickselectOptions& o,
                        bool capture) {
  const datamunge_algorithms_QuickselectOptions c{o.median_of_medians, o.max_operations, o.max_trace_entries};
  datamunge_algorithms_QuickselectResult        r{};
  if (capture)
    base::check(datamunge_algorithms_quickselect_trace(data.data(), data.size(), k, &c, &r));
  else
    base::check(datamunge_algorithms_quickselect_run(data.data(), data.size(), k, &c, &r));
  struct Owner {
    datamunge_algorithms_QuickselectResult* p;
    ~Owner() { datamunge_algorithms_QuickselectResult_free(p); }
  } owner{&r};
  QuickselectResult out;
  out.value = r.value;
  out.values.assign(r.values, r.values + r.size);
  out.steps.reserve(r.step_count);
  for (std::size_t i = 0; i < r.step_count; ++i) {
    const auto&   s = r.steps[i];
    const auto*   v = r.step_values + s.values_offset;
    out.steps.push_back({s.lo, s.hi, s.rank, s.equal_begin, s.equal_end, s.depth, s.pivot,
                         std::vector<std::int64_t>(v, v + (s.hi - s.lo))});
  }
  out.comparisons = r.comparisons;
  out.swaps       = r.swaps;
  out.writes      = r.writes;
  out.operations  = r.operations;
  out.partitions  = r.partitions;
  return out;
}
} // namespace
QuickselectResult
quickselect_run(std::vector<std::int64_t> data, std::size_t k, const QuickselectOptions& o) {
  return solve(data, k, o, false);
}
QuickselectResult
quickselect_trace(std::vector<std::int64_t> data, std::size_t k, const QuickselectOptions& o) {
  return solve(data, k, o, true);
}
std::int64_t quickselect(std::vector<std::int64_t> data, std::size_t k) {
  std::int64_t out = 0;
  base::check(datamunge_algorithms_quickselect(data.data(), data.size(), k, &out));
  return out;
}
std::int64_t quickselect_mom(std::vector<std::int64_t> data, std::size_t k) {
  std::int64_t out = 0;
  base::check(datamunge_algorithms_quickselect_mom(data.data(), data.size(), k, &out));
  return out;
}
std::vector<QuickselectScaling> quickselect_scaling(
    const std::vector<std::size_t>& sizes,
    std::size_t                     trials,
    std::uint64_t                   seed,
    std::size_t                     max_keys) {
  std::vector<datamunge_algorithms_QuickselectScaling> rows(sizes.size());
  base::check(
      datamunge_algorithms_quickselect_scaling(sizes.data(), sizes.size(), trials, seed, max_keys, rows.data()));
  std::vector<QuickselectScaling> out;
  out.reserve(rows.size());
  for (const auto& r : rows)
    out.push_back({r.size, r.trials, r.comparisons, r.bfprt_comparisons});
  return out;
}
} // namespace datamunge::algorithms
