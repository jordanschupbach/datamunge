/// @file package_merge.cpp
/// @brief C++ wrapper over the C package-merge producer (package_merge.h).
#include <datamunge/algorithms/package_merge.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C options.
datamunge_algorithms_PackageMergeOptions to_c(const PackageMergeOptions& o) {
  return {o.max_symbols, o.max_member_copies, o.max_trace_entries};
}
/// @brief Converts a C run (not released here).
PackageMergeRun convert(const datamunge_algorithms_PackageMergeRun& c) {
  PackageMergeRun r;
  r.lengths.assign(c.lengths, c.lengths + c.length_count);
  r.weighted_cost = {c.weighted_cost.high, c.weighted_cost.low};
  r.requested_max_length = c.requested_max_length;
  r.effective_levels = c.effective_levels;
  r.actual_max_length = c.actual_max_length;
  r.kraft_sum = c.kraft_sum;
  r.kraft_equality = c.kraft_equality;
  r.work = {c.work.levels, c.work.packages, c.work.member_copies, c.work.selected_member_visits, c.work.pruned_coins};
  return r;
}
} // namespace
std::string package_merge_cost_decimal(PackageMergeCost value) {
  char text[DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_COST_TEXT_SIZE];
  const auto size = datamunge_algorithms_package_merge_cost_decimal({value.high, value.low}, text);
  return std::string(text, size);
}
double package_merge_cost_approximation(PackageMergeCost value) {
  return datamunge_algorithms_package_merge_cost_approximation({value.high, value.low});
}
std::vector<int> package_merge(const std::vector<std::uint64_t>& weights, int max_len) {
  return package_merge_run(weights, max_len, {}).lengths;
}
PackageMergeRun package_merge_run(
    const std::vector<std::uint64_t>& weights,
    int                               max_len,
    PackageMergeOptions               options) {
  datamunge_algorithms_PackageMergeRun c{};
  base::check(datamunge_algorithms_package_merge_run(weights.data(), weights.size(), max_len, to_c(options), &c));
  struct Guard {
    datamunge_algorithms_PackageMergeRun* p;
    ~Guard() { datamunge_algorithms_PackageMergeRun_free(p); }
  } guard{&c};
  return convert(c);
}
PackageMergeTrace package_merge_trace(
    const std::vector<std::uint64_t>& weights,
    int                               max_len,
    PackageMergeOptions               options) {
  datamunge_algorithms_PackageMergeTrace c{};
  base::check(datamunge_algorithms_package_merge_trace(weights.data(), weights.size(), max_len, to_c(options), &c));
  struct Guard {
    datamunge_algorithms_PackageMergeTrace* p;
    ~Guard() { datamunge_algorithms_PackageMergeTrace_free(p); }
  } guard{&c};
  PackageMergeTrace t;
  t.weights = weights;
  t.run = convert(c.run);
  t.coins.reserve(c.coin_count);
  for (std::size_t i = 0; i < c.coin_count; ++i) {
    const auto& k = c.coins[i];
    t.coins.push_back({k.id, {k.cost.high, k.cost.low}, std::vector<std::size_t>(k.members, k.members + k.member_count),
                       k.package, k.left, k.right, k.level});
  }
  t.levels.reserve(c.level_count);
  for (std::size_t i = 0; i < c.level_count; ++i) {
    const auto& l = c.levels[i];
    PackageMergeLevel row;
    row.level = l.level;
    row.coins.assign(l.coins, l.coins + l.coin_count);
    row.discarded_unpaired = l.discarded_unpaired;
    row.pruned = l.pruned;
    t.levels.push_back(std::move(row));
  }
  if (c.selected_count) t.selected.assign(c.selected, c.selected + c.selected_count);
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<std::uint64_t> package_merge_demo_weights() {
  std::uint64_t* c = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_package_merge_demo_weights(&c, &count));
  base::CBuffer<std::uint64_t> hold(c);
  return std::vector<std::uint64_t>(c, c + count);
}
} // namespace datamunge::algorithms
