/** @file cocktail_shaker_sort.c
 *  @brief Shared kernel for stable cocktail sort and its observed passes. */
#include <datamunge/algorithms/cocktail_shaker_sort.h>

#include <stdint.h>

/** @brief Compare one adjacent pair, carrying the original positions when requested. */
static bool exchange_pair(int* values, size_t* indices, size_t left) {
  if (values[left] <= values[left + 1]) return false;
  const int value = values[left];
  values[left] = values[left + 1];
  values[left + 1] = value;
  if (indices) {
    const size_t index = indices[left];
    indices[left] = indices[left + 1];
    indices[left + 1] = index;
  }
  return true;
}

/** @brief Execute strict adjacent passes and optionally publish the actual work and states. */
static datamunge_status sort(int* values, size_t count, size_t max_passes, size_t* indices,
                             datamunge_algorithms_CocktailSortObserver observer, void* userdata,
                             size_t* comparisons_out, size_t* swaps_out) {
  size_t comparisons = 0, swaps = 0, passes = 0;
  if (count > 1) {
    size_t lo = 0, hi = count - 1;
    bool forward = true;
    for (;;) {
      if (max_passes && passes == max_passes)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cocktail sort pass limit");
      datamunge_algorithms_CocktailSortPass pass = {
          .forward = forward, .lo = lo, .hi = hi, .key_comparisons = hi > lo ? hi - lo : 0};
      if (forward) {
        for (size_t i = lo; i < hi; ++i) pass.swaps += exchange_pair(values, indices, i);
        if (pass.swaps) --hi;
      } else {
        for (size_t i = hi; i > lo; --i) pass.swaps += exchange_pair(values, indices, i - 1);
        ++lo;
      }
      if (max_passes) {
        if (pass.key_comparisons > SIZE_MAX - comparisons || pass.swaps > SIZE_MAX - swaps)
          return datamunge_error(DATAMUNGE_OVERFLOW, "cocktail sort counter overflow");
        comparisons += pass.key_comparisons;
        swaps += pass.swaps;
        ++passes;
        pass.next_lo = lo;
        pass.next_hi = hi;
        pass.stopped = !pass.swaps;
        if (observer) DATAMUNGE_TRY(observer(userdata, pass, values, indices, count));
      }
      if (!pass.swaps) break;
      forward = !forward;
    }
  }
  if (comparisons_out) *comparisons_out = comparisons;
  if (swaps_out) *swaps_out = swaps;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_cocktail_shaker_sort(int* values, size_t count) {
  (void)sort(values, count, 0, NULL, NULL, NULL, NULL, NULL);
}

datamunge_status datamunge_algorithms_cocktail_shaker_sort_trace(
    int* values, size_t count, size_t max_passes, size_t* indices, datamunge_algorithms_CocktailSortObserver observer,
    void* userdata, size_t* key_comparisons, size_t* swaps) {
  if (!max_passes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cocktail sort requires a positive pass limit");
  for (size_t i = 0; i < count; ++i) indices[i] = i;
  return sort(values, count, max_passes, indices, observer, userdata, key_comparisons, swaps);
}
