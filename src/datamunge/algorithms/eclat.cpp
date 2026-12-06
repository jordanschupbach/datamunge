/// @file eclat.cpp
/// @brief C++ row, lifetime and observation adapters for the native Eclat miner.
#include <datamunge/algorithms/eclat.h>

#include <datamunge/algorithms/eclat.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

using Rows = std::vector<std::vector<std::size_t>>;

/// @brief Borrow each transaction without normalizing or copying its bytes.
std::vector<datamunge_cvec_sz> row_views(const Rows& transactions) {
  std::vector<datamunge_cvec_sz> rows;
  rows.reserve(transactions.size());
  for (const auto& row : transactions)
    rows.push_back(datamunge_cvec_sz_of(row.data(), row.size()));
  return rows;
}

/// @brief Own the contents of a contiguous native snapshot or result.
std::vector<std::size_t> copy(datamunge_cvec_sz view) {
  if (!view.size)
    return {};
  return {view.data, view.data + view.size};
}

/// @brief Copy the actual work fields into the public C++ type.
EclatWork work(const datamunge_algorithms_EclatWork& w) {
  return {
      w.transactions,
      w.raw_items,
      w.incidences,
      w.frequent_singletons,
      w.intersections,
      w.intersection_steps,
      w.matched_tids,
      w.emitted_itemsets,
      w.peak_frames};
}

/// @brief Own the canonically ordered sets returned by C.
std::vector<FrequentItemset> itemsets(const datamunge_algorithms_EclatResult& result) {
  std::vector<FrequentItemset> out;
  out.reserve(result.count);
  for (std::size_t i = 0; i < result.count; ++i) {
    const auto& set = result.itemsets[i];
    out.push_back({copy(datamunge_cvec_sz_of(set.items, set.count)), set.support});
  }
  return out;
}

/// @brief Retain a native state in its actual creation order.
datamunge_status record_state(void* user, const datamunge_algorithms_EclatState* state) noexcept {
  return base::guard([&] {
    auto& trace = *static_cast<EclatTrace*>(user);
    trace.states.push_back(
        {{copy(state->items), state->tids.size},
         copy(state->tids),
         state->left,
         state->right,
         state->steps,
         state->frequent});
  });
}

/// @brief Retain the true depth-first emission order.
datamunge_status record_emit(void* user, std::size_t index) noexcept {
  return base::guard([&] { static_cast<EclatTrace*>(user)->emitted.push_back(index); });
}

} // namespace

std::vector<ItemTidset> vertical_tidsets(const Rows& transactions) {
  const auto                           rows = row_views(transactions);
  datamunge_algorithms_VerticalTidsets native{};
  base::check(datamunge_algorithms_vertical_tidsets({rows.data(), rows.size()}, &native));
  const base::
      Handle<datamunge_algorithms_VerticalTidsets, datamunge_algorithms_VerticalTidsets_free>
                          owner(&native);
  std::vector<ItemTidset> out;
  out.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i)
    out.push_back({native.items[i].item, copy(native.items[i].tids)});
  return out;
}

std::size_t eclat_trace_base_entries(const Rows& transactions) {
  std::size_t count = transactions.size();
  for (const auto& row : transactions)
    base::check(datamunge_algorithms_eclat_trace_add_entries(&count, row.size()));
  return count;
}

EclatResult eclat_frequent_itemsets_work(const Rows& transactions, std::size_t threshold) {
  const auto                       rows = row_views(transactions);
  datamunge_algorithms_EclatResult native{};
  base::check(
      datamunge_algorithms_eclat({rows.data(), rows.size()}, threshold, 0, nullptr, &native));
  const base::Handle<datamunge_algorithms_EclatResult, datamunge_algorithms_EclatResult_free> owner(
      &native);
  return {itemsets(native), work(native.work)};
}

std::vector<FrequentItemset> eclat_frequent_itemsets(
    const Rows& transactions,
    std::size_t threshold) {
  return eclat_frequent_itemsets_work(transactions, threshold).itemsets;
}

EclatTrace eclat_trace(const Rows& transactions, std::size_t threshold, std::size_t max_entries) {
  const auto                               rows = row_views(transactions);
  EclatTrace                               trace;
  const datamunge_algorithms_EclatObserver observe{record_state, record_emit, &trace};
  datamunge_algorithms_EclatResult         native{};
  base::check(datamunge_algorithms_eclat(
      {rows.data(), rows.size()}, threshold, max_entries, &observe, &native));
  const base::Handle<datamunge_algorithms_EclatResult, datamunge_algorithms_EclatResult_free> owner(
      &native);
  trace.transactions      = transactions;
  trace.min_support_count = threshold;
  trace.singleton_count   = native.singleton_count;
  trace.itemsets          = itemsets(native);
  trace.work              = work(native.work);
  trace.captured_entries  = native.captured_entries;
  return trace;
}

} // namespace datamunge::algorithms
