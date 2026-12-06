/// @file fp_growth.cpp
/// @brief C++ adapters for native FP-growth, including independent trace ownership.
#include <datamunge/algorithms/fp_growth.h>

#include <datamunge/algorithms/fp_growth.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

using Rows         = std::vector<std::vector<std::size_t>>;
using NativeResult = datamunge_algorithms_FPGrowthResult;
using ResultOwner  = base::Handle<NativeResult, datamunge_algorithms_FPGrowthResult_free>;

/// @brief Borrow the original baskets for a native call.
std::vector<datamunge_cvec_sz> views(const Rows& rows) {
  std::vector<datamunge_cvec_sz> out;
  out.reserve(rows.size());
  for (const auto& row : rows)
    out.push_back(datamunge_cvec_sz_of(row.data(), row.size()));
  return out;
}

/// @brief Retain one contiguous native sequence.
std::vector<std::size_t> copy(datamunge_cvec_sz view) {
  if (!view.size)
    return {};
  return {view.data, view.data + view.size};
}

/// @brief Retain the canonical itemsets returned by the native kernel.
std::vector<FrequentItemset> itemsets(const NativeResult& native) {
  std::vector<FrequentItemset> out;
  out.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& set = native.itemsets[i];
    out.push_back({copy(datamunge_cvec_sz_of(set.items, set.count)), set.support});
  }
  return out;
}

/// @brief Transfer the actual counters field for field.
FPGrowthWork work(const datamunge_algorithms_FPGrowthWork& w) {
  return {
      w.transactions,
      w.raw_items,
      w.incidences,
      w.trees_built,
      w.nonempty_trees,
      w.nodes_created,
      w.frequency_item_visits,
      w.filter_item_visits,
      w.insert_visits,
      w.reused_nodes,
      w.header_count_visits,
      w.header_extract_visits,
      w.parent_hops,
      w.conditional_paths,
      w.emitted_itemsets,
      w.emitted_items,
      w.peak_frames,
      w.peak_live_nodes};
}

/// @brief Copy the raw baskets after the native quota admits them.
datamunge_status record_input(void* user, datamunge_algorithms_Transactions transactions) noexcept {
  return base::guard([&] {
    auto& out = static_cast<FPGrowthTrace*>(user)->transactions;
    out.reserve(transactions.count);
    for (std::size_t i = 0; i < transactions.count; ++i)
      out.push_back(copy(transactions.rows[i]));
  });
}

/// @brief Copy one actual initial or conditional tree into the caller's trace.
datamunge_status record_tree(void* user, const datamunge_algorithms_FPGrowthTree* tree) noexcept {
  return base::guard([&] {
    FPGrowthTree out;
    out.prefix = copy(tree->prefix);
    out.order  = copy(tree->order);
    out.nodes.reserve(tree->node_count);
    for (std::size_t i = 0; i < tree->node_count; ++i) {
      const auto& node = tree->nodes[i];
      out.nodes.push_back({node.item, node.count, node.parent});
    }
    out.header.reserve(tree->header_count);
    for (std::size_t i = 0; i < tree->header_count; ++i) {
      const auto& entry = tree->headers[i];
      out.header.push_back({entry.item, copy(entry.nodes)});
    }
    static_cast<FPGrowthTrace*>(user)->trees.push_back(std::move(out));
  });
}

/// @brief Copy one actual emission and the conditional paths produced for it.
datamunge_status record_step(void* user, const datamunge_algorithms_FPGrowthStep* step) noexcept {
  return base::guard([&] {
    FPGrowthStep out{step->tree, step->item, step->support, step->child, copy(step->pattern), {}};
    out.base.reserve(step->base_count);
    for (std::size_t i = 0; i < step->base_count; ++i)
      out.base.push_back({copy(step->base[i].items), step->base[i].weight});
    static_cast<FPGrowthTrace*>(user)->steps.push_back(std::move(out));
  });
}

} // namespace

std::size_t fp_growth_trace_base_entries(const Rows& rows) {
  std::size_t result = rows.size();
  for (const auto& row : rows)
    base::check(datamunge_algorithms_fp_growth_trace_add_entries(&result, row.size()));
  return result;
}

FPGrowthResult fp_growth_frequent_itemsets_work(const Rows& rows, std::size_t threshold) {
  const auto   borrowed = views(rows);
  NativeResult native{};
  base::check(datamunge_algorithms_fp_growth(
      {borrowed.data(), borrowed.size()}, threshold, nullptr, &native));
  const ResultOwner owner(&native);
  return {itemsets(native), work(native.work)};
}

std::vector<FrequentItemset> fp_growth_frequent_itemsets(const Rows& rows, std::size_t threshold) {
  return fp_growth_frequent_itemsets_work(rows, threshold).itemsets;
}

FPGrowthTrace fp_growth_trace(const Rows& rows, std::size_t threshold, std::size_t cap) {
  FPGrowthTrace                               out;
  const auto                                  borrowed = views(rows);
  const datamunge_algorithms_FPGrowthObserver observer{
      &out, record_input, record_tree, record_step, cap};
  NativeResult native{};
  base::check(datamunge_algorithms_fp_growth(
      {borrowed.data(), borrowed.size()}, threshold, &observer, &native));
  const ResultOwner owner(&native);
  out.min_support_count = threshold;
  out.itemsets          = itemsets(native);
  out.work              = work(native.work);
  out.captured_entries  = native.captured_entries;
  return out;
}

Rows fp_growth_example_transactions() {
  const auto native = datamunge_algorithms_fp_growth_example_transactions();
  Rows       rows;
  rows.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i)
    rows.push_back(copy(native.rows[i]));
  return rows;
}

std::vector<std::string> fp_growth_example_labels() {
  std::size_t              count{};
  const auto*              labels = datamunge_algorithms_fp_growth_example_labels(&count);
  std::vector<std::string> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(labels[i].data, labels[i].size);
  return out;
}

} // namespace datamunge::algorithms
