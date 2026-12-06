/// @file cocktail_shaker_sort.cpp
/// @brief C++ adapters for cocktail shaker sort and its observed passes.
#include <datamunge/algorithms/cocktail_shaker_sort.h>
#include <datamunge/algorithms/exchange_sorts.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>
#include <utility>

namespace datamunge::algorithms {
namespace {

/// @brief Copy one observed C pass into an owned C++ snapshot.
datamunge_status record_pass(void* userdata, datamunge_algorithms_CocktailSortPass pass,
                            const int* values, const std::size_t* indices, std::size_t count) noexcept {
  return base::guard([&] {
    auto& trace = *static_cast<CocktailSortTrace*>(userdata);
    trace.passes.push_back({pass.forward, pass.lo, pass.hi, pass.next_lo, pass.next_hi, pass.key_comparisons,
                            pass.swaps, pass.stopped, {values, values + count}, {indices, indices + count}});
  });
}

} // namespace

std::vector<int> cocktail_shaker_sort(std::vector<int> a) {
  datamunge_algorithms_cocktail_shaker_sort(a.data(), a.size());
  return a;
}

CocktailSortTrace cocktail_shaker_sort_trace(std::vector<int> a, std::size_t max_passes) {
  if (!max_passes) throw std::invalid_argument("cocktail sort requires a positive pass limit");
  CocktailSortTrace trace;
  trace.input = a;
  trace.original_indices.resize(a.size());
  base::check(datamunge_algorithms_cocktail_shaker_sort_trace(
      a.data(), a.size(), max_passes, trace.original_indices.data(), record_pass, &trace, &trace.key_comparisons,
      &trace.swaps));
  trace.output = std::move(a);
  return trace;
}

} // namespace datamunge::algorithms
