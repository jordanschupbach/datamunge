/// @file merge.cpp
/// @brief C++ wrapper over the C merge producers (datamunge/algorithms/merge.h).
#include <datamunge/algorithms/merge.h>
#include <datamunge/algorithms/merge.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C views of the runs.
std::vector<datamunge_algorithms_MergeRun> runs(const std::vector<std::vector<int>>& lists) {
  std::vector<datamunge_algorithms_MergeRun> out;
  out.reserve(lists.size());
  for (const auto& row : lists)
    out.push_back({row.data(), row.size()});
  return out;
}
/// @brief Converts C work counters.
MergeWork work_from_c(const datamunge_algorithms_MergeWork& w) {
  return {w.input_values, w.pushes,  w.pops, w.node_comparisons,
          w.emitted,      w.discarded_duplicates, w.peak_heap};
}
} // namespace
std::vector<int> simple_merge(const std::vector<int>& a, const std::vector<int>& b) {
  int* out = nullptr;
  base::check(datamunge_algorithms_simple_merge(a.data(), a.size(), b.data(), b.size(), &out));
  base::CBuffer<int> owned(out);
  return std::vector<int>(out, out + a.size() + b.size());
}
std::vector<int> k_way_merge(const std::vector<std::vector<int>>& lists) {
  return k_way_merge_analyze(lists, false).values;
}
std::vector<int> union_merge(const std::vector<std::vector<int>>& lists) {
  return k_way_merge_analyze(lists, true).values;
}
MergeAnalysis k_way_merge_analyze(const std::vector<std::vector<int>>& lists, bool unique) {
  const auto r = runs(lists);
  struct Owner {
    datamunge_algorithms_MergeAnalysis a{};
    ~Owner() { datamunge_algorithms_MergeAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_k_way_merge_analyze(r.data(), r.size(), unique, &o.a));
  MergeAnalysis out;
  out.values.assign(o.a.values, o.a.values + o.a.value_count);
  out.work = work_from_c(o.a.work);
  return out;
}
MergeTrace k_way_merge_trace(
    const std::vector<std::vector<int>>& lists,
    bool                                 unique,
    std::size_t                          max_entries) {
  const auto r = runs(lists);
  struct Owner {
    datamunge_algorithms_MergeTrace t{};
    ~Owner() { datamunge_algorithms_MergeTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_k_way_merge_trace(r.data(), r.size(), unique, max_entries, &o.t));
  MergeTrace out;
  out.lists.reserve(o.t.list_count);
  for (std::size_t l = 0; l < o.t.list_count; ++l)
    out.lists.emplace_back(o.t.lists[l].data, o.t.lists[l].data + o.t.lists[l].size);
  out.values.assign(o.t.values, o.t.values + o.t.value_count);
  out.work = work_from_c(o.t.work);
  out.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    out.steps.push_back({static_cast<MergeHeapKind>(s.kind), s.value, s.list, s.index, s.heap_before,
                         s.heap_after, s.emitted});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
