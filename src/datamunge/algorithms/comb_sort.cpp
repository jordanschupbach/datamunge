/// @file comb_sort.cpp
/// @brief C++ adapters for comb sort, its traces, and the bubble sort baseline.
#include <datamunge/algorithms/comb_sort.h>
#include <datamunge/algorithms/comb_sort.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>
#include <utility>

namespace datamunge::algorithms {
namespace {

/// @brief Attach checked counters to the vector sorted in place by the C core.
ExchangeSortWork make_work(std::vector<int> values, datamunge_algorithms_ExchangeSortWork work) {
  return {std::move(values), work.key_comparisons, work.swaps, work.pass_count, work.gap_one_passes};
}

/// @brief Copy one actual scan into the C++ trace, guarding vector allocation failures.
datamunge_status record_pass(void* userdata, std::size_t gap, std::size_t swaps, bool stopped,
                            const int* values, const std::size_t* indices, std::size_t count) noexcept {
  return base::guard([&] {
    auto& trace = *static_cast<CombSortTrace*>(userdata);
    trace.passes.push_back({gap, count - gap, swaps, stopped, {values, values + count}, {indices, indices + count}});
  });
}

} // namespace

std::size_t comb_sort_next_gap(std::size_t gap) noexcept {
  return datamunge_algorithms_comb_sort_next_gap(gap);
}

std::vector<int> comb_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_comb_sort(a.data(), a.size(), nullptr));
  return a;
}

ExchangeSortWork comb_sort_work(std::vector<int> a) {
  datamunge_algorithms_ExchangeSortWork work{};
  base::check(datamunge_algorithms_comb_sort(a.data(), a.size(), &work));
  return make_work(std::move(a), work);
}

CombSortTrace comb_sort_trace(std::vector<int> a, std::size_t max_passes) {
  if (!max_passes) throw std::invalid_argument("comb sort requires a positive pass limit");
  CombSortTrace trace;
  trace.input = a;
  trace.original_indices.resize(a.size());
  datamunge_algorithms_ExchangeSortWork work{};
  base::check(datamunge_algorithms_comb_sort_trace(a.data(), a.size(), max_passes, trace.original_indices.data(),
                                                   record_pass, &trace, &work));
  trace.work = make_work(std::move(a), work);
  return trace;
}

ExchangeSortWork bubble_sort_work(std::vector<int> a) {
  datamunge_algorithms_ExchangeSortWork work{};
  base::check(datamunge_algorithms_bubble_sort_work(a.data(), a.size(), &work));
  return make_work(std::move(a), work);
}

} // namespace datamunge::algorithms
