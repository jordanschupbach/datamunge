/** @file exchange_sorts.c
 *  @brief Greedy pancake sort and its producing-site observers. */
#include <datamunge/algorithms/exchange_sorts.h>

#include <stdbool.h>
#include <stdint.h>

/** @brief Check the remaining logical history capacity before emitting a record. */
static datamunge_status retain(size_t count, size_t* remaining) {
  if (count > *remaining) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pancake history cap");
  *remaining -= count;
  return DATAMUNGE_OK;
}

/** @brief Reverse exactly the specified prefix. */
static void reverse_prefix(int* values, size_t prefix) {
  for (size_t left = 0, right = prefix - 1; left < right; ++left, --right) {
    const int temp = values[left];
    values[left] = values[right];
    values[right] = temp;
  }
}

/** @brief Run the shared greedy loop and call the observers when their events occur. */
static datamunge_status sort(int* values, size_t count, bool trace, size_t remaining,
                             datamunge_algorithms_PancakeFlipObserver flip,
                             datamunge_algorithms_PancakeStepObserver step, void* userdata) {
  if (trace) DATAMUNGE_TRY(retain(count, &remaining));
  size_t flips = 0;
  for (size_t prefix = count; prefix > 1; --prefix) {
    size_t maximum = 0;
    for (size_t i = 1; i < prefix; ++i)
      if (values[i] > values[maximum]) maximum = i;
    const size_t begin = flips;
    if (maximum != prefix - 1) {
      const size_t reversals[] = {maximum + 1, prefix};
      for (size_t i = maximum == 0 ? 1 : 0; i < 2; ++i) {
        if (trace) DATAMUNGE_TRY(retain(count, &remaining));
        reverse_prefix(values, reversals[i]);
        ++flips;
        if (flip) DATAMUNGE_TRY(flip(userdata, reversals[i], values, count));
      }
    }
    if (trace) {
      DATAMUNGE_TRY(retain(count, &remaining));
      DATAMUNGE_TRY(retain(1, &remaining));
      if (step) DATAMUNGE_TRY(step(userdata, prefix, maximum, begin, flips, values, count));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pancake_sort(int* values, size_t count,
                                                  datamunge_algorithms_PancakeFlipObserver flip, void* userdata) {
  return sort(values, count, false, 0, flip, NULL, userdata);
}

datamunge_status datamunge_algorithms_pancake_sort_trace(
    int* values, size_t count, size_t max_entries, datamunge_algorithms_PancakeFlipObserver flip,
    datamunge_algorithms_PancakeStepObserver step, void* userdata) {
  return sort(values, count, true, max_entries ? max_entries : SIZE_MAX, flip, step, userdata);
}
