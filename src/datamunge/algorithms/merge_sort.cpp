/// @file merge_sort.cpp
/// @brief C++ wrapper over the C merge sort (datamunge/algorithms/merge_sort.h).

#include <datamunge/algorithms/merge_sort.h>
#include <datamunge/algorithms/merge_sort.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts C counters.
MergeSortWork work_from_c(const datamunge_algorithms_MergeSortWork& w) {
  return {w.comparisons, w.scratch_writes, w.copy_writes, w.merges, w.max_depth};
}
/// @brief Converts C items.
std::vector<MergeSortItem> items_from_c(const datamunge_algorithms_MergeSortItem* p, std::size_t n) {
  std::vector<MergeSortItem> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({p[i].key, p[i].tag});
  return out;
}
/// @brief Converts pairs to C pairs.
std::vector<datamunge_algorithms_MergeSortPair> pairs_to_c(const std::vector<std::pair<int, int>>& data) {
  std::vector<datamunge_algorithms_MergeSortPair> out;
  out.reserve(data.size());
  for (const auto& p : data)
    out.push_back({p.first, p.second});
  return out;
}
/// @brief Copies a C trace.
MergeSortTrace trace_from_c(const datamunge_algorithms_MergeSortTrace& t) {
  MergeSortTrace out;
  out.input  = items_from_c(t.input, t.item_count);
  out.output = items_from_c(t.output, t.item_count);
  out.work   = work_from_c(t.work);
  out.comparisons.reserve(t.comparison_count);
  for (std::size_t i = 0; i < t.comparison_count; ++i) {
    const auto& c = t.comparisons[i];
    out.comparisons.push_back({c.lo, c.mid, c.hi, c.left, c.right, c.left_key, c.right_key, c.take_right});
  }
  out.writes.reserve(t.write_count);
  for (std::size_t i = 0; i < t.write_count; ++i) {
    const auto& w = t.writes[i];
    out.writes.push_back({w.copyback, w.source, w.destination, {w.item.key, w.item.tag}});
  }
  out.merges.reserve(t.merge_count);
  for (std::size_t i = 0; i < t.merge_count; ++i) {
    const auto& m = t.merges[i];
    out.merges.push_back({m.lo, m.mid, m.hi, m.first_write, m.past_write});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
/// @brief Owns a C trace.
struct TraceOwner {
  datamunge_algorithms_MergeSortTrace t{};
  ~TraceOwner() { datamunge_algorithms_MergeSortTrace_free(&t); }
};
} // namespace
void merge_sort(std::vector<std::int64_t>& data) {
  base::check(datamunge_algorithms_merge_sort_i64(data.data(), data.size(), nullptr));
}
void merge_sort_pairs(std::vector<std::pair<int, int>>& data) {
  auto c = pairs_to_c(data);
  base::check(datamunge_algorithms_merge_sort_pairs(c.data(), c.size(), nullptr));
  for (std::size_t i = 0; i < c.size(); ++i)
    data[i] = {c[i].first, c[i].second};
}
MergeSortAnalysis merge_sort_analyze(const std::vector<std::int64_t>& data) {
  MergeSortAnalysis                  out;
  datamunge_algorithms_MergeSortWork w{};
  out.values = data;
  base::check(datamunge_algorithms_merge_sort_i64(out.values.data(), out.values.size(), &w));
  out.work = work_from_c(w);
  return out;
}
MergeSortTrace merge_sort_trace(const std::vector<std::int64_t>& data, std::size_t limit) {
  TraceOwner o;
  base::check(datamunge_algorithms_merge_sort_trace(data.data(), data.size(), limit, &o.t));
  return trace_from_c(o.t);
}
MergeSortTrace merge_sort_pairs_trace(
    const std::vector<std::pair<int, int>>& data,
    std::size_t                             limit) {
  const auto c = pairs_to_c(data);
  TraceOwner o;
  base::check(datamunge_algorithms_merge_sort_pairs_trace(c.data(), c.size(), limit, &o.t));
  return trace_from_c(o.t);
}
std::size_t merge_sort_comparison_bound(std::size_t n) {
  std::size_t b = 0;
  base::check(datamunge_algorithms_merge_sort_comparison_bound(n, &b));
  return b;
}
std::vector<std::int64_t> merge_sort_demo_values() {
  std::size_t n = 0;
  const auto* v = datamunge_algorithms_merge_sort_demo_values(&n);
  return std::vector<std::int64_t>(v, v + n);
}
std::vector<std::pair<int, int>> merge_sort_demo_pairs() {
  std::size_t                      n = 0;
  const auto*                      p = datamunge_algorithms_merge_sort_demo_pairs(&n);
  std::vector<std::pair<int, int>> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(p[i].first, p[i].second);
  return out;
}
} // namespace datamunge::algorithms
