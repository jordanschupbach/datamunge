/** @file comb_sort_test.c
 *  @brief Check comb and bubble work counts, trace identity, and callback failure. */
#include <datamunge/algorithms/comb_sort.h>

#include <limits.h>
#include <stdint.h>

#include "../check.h"

static datamunge_status check_pass(void* userdata, size_t gap, size_t swaps, bool stopped,
                                   const int* values, const size_t* indices, size_t count) {
  size_t* passes = userdata;
  const size_t actual_indices[] = {2, 1, 0};
  CHECK(count == 3);
  CHECK(values[0] == INT_MIN && values[1] == INT_MAX && values[2] == INT_MAX);
  CHECK(memcmp(indices, actual_indices, sizeof actual_indices) == 0);
  CHECK(gap == (*passes ? 1u : 2u) && swaps == (*passes ? 0u : 1u) && stopped == (*passes != 0));
  ++*passes;
  return DATAMUNGE_OK;
}

static datamunge_status abort_pass(void* userdata, size_t gap, size_t swaps, bool stopped,
                                   const int* values, const size_t* indices, size_t count) {
  (void)userdata;
  (void)gap;
  (void)swaps;
  (void)stopped;
  (void)values;
  (void)indices;
  (void)count;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "observer stopped");
}

int main(void) {
  CHECK(datamunge_algorithms_comb_sort_next_gap(0) == 1);
  CHECK(datamunge_algorithms_comb_sort_next_gap(SIZE_MAX) == (SIZE_MAX / 13) * 10 + (SIZE_MAX % 13) * 10 / 13);

  int values[] = {INT_MAX, INT_MAX, INT_MIN};
  datamunge_algorithms_ExchangeSortWork work = {0};
  size_t indices[3], passes = 0;
  CHECK_OK(datamunge_algorithms_comb_sort_trace(values, 3, 2, indices, check_pass, &passes, &work));
  CHECK(passes == 2 && work.pass_count == 2 && work.gap_one_passes == 1);
  CHECK(work.key_comparisons == 3 && work.swaps == 1);
  CHECK_STATUS(datamunge_algorithms_comb_sort_trace(values, 3, 1, indices, NULL, NULL, &work),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_comb_sort_trace(values, 3, 0, indices, NULL, NULL, &work),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_comb_sort_trace(values, 3, 2, indices, abort_pass, NULL, &work),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "observer stopped");

  int reversed[] = {3, 2, 1};
  CHECK_OK(datamunge_algorithms_bubble_sort_work(reversed, 3, &work));
  CHECK(work.pass_count == 3 && work.gap_one_passes == 3 && work.key_comparisons == 6 && work.swaps == 3);
  CHECK(reversed[0] == 1 && reversed[1] == 2 && reversed[2] == 3);
  CHECK_OK(datamunge_algorithms_comb_sort(NULL, 0, NULL));
  return check_finish();
}
