/** @file selection_sort_test.c
 *  @brief The C selection sort: exact comparison counts, pass records, study arrays and policies. */
#include <datamunge/algorithms/selection_sort.h>

#include "../check.h"

int main(void) {
  int v[5] = {3, 1, 4, 1, 5};
  datamunge_algorithms_SelectionSortRun r;
  CHECK_OK(datamunge_algorithms_selection_sort_run(v, 5, datamunge_algorithms_SelectionSortOptions_default(), 1, &r));
  CHECK(v[0] == 1 && v[1] == 1 && v[2] == 3 && v[3] == 4 && v[4] == 5);
  CHECK(r.comparisons == 10); /* n(n-1)/2 */
  CHECK(r.swaps == 3 && r.steps_size == 4);
  CHECK(r.steps[0].minimum_index == 1 && r.steps[0].swapped && r.steps[0].comparisons == 4);
  CHECK(r.steps[1].minimum_index == 3 && r.steps[1].minimum == 1);
  CHECK(!r.steps[3].swapped && r.afters[3 * 5 + 4] == 5);
  datamunge_algorithms_SelectionSortRun_free(&r);
  datamunge_algorithms_SelectionSortRun_free(NULL);
  CHECK_OK(datamunge_algorithms_selection_sort_run(NULL, 0, datamunge_algorithms_SelectionSortOptions_default(), 1, &r));
  CHECK(r.comparisons == 0 && r.steps_size == 0);
  datamunge_algorithms_SelectionSortRun_free(&r);

  int ex[DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_TOTAL];
  datamunge_algorithms_selection_sort_example_arrays(ex);
  /* Each array is a permutation of 0..n-1. */
  int ok = 1;
  size_t offset = 0;
  for (int k = 0; k < DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_COUNT; ++k) {
    const int n = 5 * (k + 1);
    long long sum = 0;
    for (int i = 0; i < n; ++i) sum += ex[offset + (size_t)i];
    ok &= sum == (long long)n * (n - 1) / 2;
    offset += (size_t)n;
  }
  CHECK(ok && offset == DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_TOTAL);
  CHECK_OK(datamunge_algorithms_selection_sort_run(ex + 4100 - 200, 200, datamunge_algorithms_SelectionSortOptions_default(), 0, &r));
  CHECK(r.comparisons == 19900 && ex[4100 - 200] == 0 && ex[4099] == 199);
  datamunge_algorithms_SelectionSortRun_free(&r);

  datamunge_algorithms_SelectionSortOptions o = {4, 0, 0};
  CHECK_STATUS(datamunge_algorithms_selection_sort_run(v, 5, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "selection: keys");
  o.max_keys = 0;
  o.max_comparisons = 9;
  CHECK_STATUS(datamunge_algorithms_selection_sort_run(v, 5, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "selection: complete comparison policy");
  o.max_comparisons = 0;
  o.max_trace_entries = 23;
  CHECK_STATUS(datamunge_algorithms_selection_sort_run(v, 5, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "selection: complete history policy");
  return check_finish();
}
