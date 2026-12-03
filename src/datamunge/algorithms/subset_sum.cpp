/// @file subset_sum.cpp
/// @brief C++ wrapper over the C exact two-half enumeration (subset_sum.h).
#include <datamunge/algorithms/subset_sum.h>
#include <datamunge/algorithms/subset_sum.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C kernel and convert its owned result.
SubsetSumRun execute(
    const std::vector<long long>& nums,
    long long                     target,
    const SubsetSumOptions&       o,
    bool                          capture) {
  const datamunge_algorithms_SubsetSumOptions co{o.max_half_subsets, o.max_records};
  datamunge_algorithms_SubsetSumRun           c{};
  base::check(capture ? datamunge_algorithms_subset_sum_trace(nums.data(), nums.size(), target, &co, &c)
                      : datamunge_algorithms_subset_sum_run(nums.data(), nums.size(), target, &co, &c));
  struct Guard {
    datamunge_algorithms_SubsetSumRun* p;
    ~Guard() { datamunge_algorithms_SubsetSumRun_free(p); }
  } guard{&c};
  SubsetSumRun r;
  r.result.found = c.found;
  r.result.indices.assign(c.indices, c.indices + c.index_count);
  r.left_size          = c.left_size;
  r.right_subsets      = c.right_subsets;
  r.left_probes        = c.left_probes;
  r.bit_tests          = c.bit_tests;
  r.selected_additions = c.selected_additions;
  r.sort_comparisons   = c.sort_comparisons;
  r.lookup_comparisons = c.lookup_comparisons;
  r.right.reserve(c.right_count);
  for (std::size_t k = 0; k < c.right_count; ++k) r.right.push_back({c.right[k].mask, c.right[k].sum});
  r.probes.reserve(c.probe_count);
  for (std::size_t k = 0; k < c.probe_count; ++k) {
    const auto& p = c.probes[k];
    r.probes.push_back({p.left_mask, p.left_sum, p.needed, p.matched, p.right_mask});
  }
  return r;
}
} // namespace
SubsetSumRun subset_sum_run(
    const std::vector<long long>& nums,
    long long                     target,
    const SubsetSumOptions&       options) {
  return execute(nums, target, options, false);
}
SubsetSumRun subset_sum_trace(
    const std::vector<long long>& nums,
    long long                     target,
    const SubsetSumOptions&       options) {
  return execute(nums, target, options, true);
}
SubsetSumResult subset_sum(const std::vector<long long>& nums, long long target) {
  return subset_sum_run(nums, target).result;
}
} // namespace datamunge::algorithms
