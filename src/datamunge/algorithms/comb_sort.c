/** @file comb_sort.c
 *  @brief Shared strict exchange loop for comb and bubble sort. */
#include <datamunge/algorithms/comb_sort.h>

#include <stdint.h>

size_t datamunge_algorithms_comb_sort_next_gap(size_t gap) {
  const size_t next = (gap / 13) * 10 + ((gap % 13) * 10) / 13;
  return next ? next : 1;
}

/** @brief Add the aggregate work for one complete scan without unsigned wrap. */
static datamunge_status count_pass(datamunge_algorithms_ExchangeSortWork* work, size_t comparisons,
                                   size_t swaps, bool gap_one) {
  if (comparisons > SIZE_MAX - work->key_comparisons || swaps > SIZE_MAX - work->swaps ||
      work->pass_count == SIZE_MAX || (gap_one && work->gap_one_passes == SIZE_MAX))
    return datamunge_error(DATAMUNGE_OVERFLOW, "exchange sort counter overflow");
  work->key_comparisons += comparisons;
  work->swaps += swaps;
  ++work->pass_count;
  work->gap_one_passes += gap_one;
  return DATAMUNGE_OK;
}

/** @brief Execute scans, shrinking the gap for comb sort and retaining identities for traces. */
static datamunge_status exchange_sort(int* values, size_t count, bool comb, size_t max_passes,
                                      size_t* indices, datamunge_algorithms_CombSortObserver observer,
                                      void* userdata, datamunge_algorithms_ExchangeSortWork* out) {
  datamunge_algorithms_ExchangeSortWork work = {0};
  if (count > 1) {
    size_t gap = count;
    size_t swaps;
    do {
      if (max_passes && work.pass_count == max_passes)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "comb sort pass limit");
      gap = comb ? datamunge_algorithms_comb_sort_next_gap(gap) : 1;
      swaps = 0;
      for (size_t i = 0; i < count - gap; ++i) {
        const size_t j = i + gap;
        if (values[i] > values[j]) {
          const int value = values[i];
          values[i] = values[j];
          values[j] = value;
          ++swaps;
          if (indices) {
            const size_t index = indices[i];
            indices[i] = indices[j];
            indices[j] = index;
          }
        }
      }
      if (out || max_passes) DATAMUNGE_TRY(count_pass(&work, count - gap, swaps, gap == 1));
      if (observer) DATAMUNGE_TRY(observer(userdata, gap, swaps, gap == 1 && !swaps, values, indices, count));
    } while (gap > 1 || swaps);
  }
  if (out) *out = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_comb_sort(int* values, size_t count,
                                               datamunge_algorithms_ExchangeSortWork* work) {
  return exchange_sort(values, count, true, 0, NULL, NULL, NULL, work);
}

datamunge_status datamunge_algorithms_comb_sort_trace(
    int* values, size_t count, size_t max_passes, size_t* indices, datamunge_algorithms_CombSortObserver observer,
    void* userdata, datamunge_algorithms_ExchangeSortWork* work) {
  if (!max_passes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "comb sort requires a positive pass limit");
  for (size_t i = 0; i < count; ++i) indices[i] = i;
  return exchange_sort(values, count, true, max_passes, indices, observer, userdata, work);
}

datamunge_status datamunge_algorithms_bubble_sort_work(int* values, size_t count,
                                                      datamunge_algorithms_ExchangeSortWork* work) {
  return exchange_sort(values, count, false, 0, NULL, NULL, NULL, work);
}
