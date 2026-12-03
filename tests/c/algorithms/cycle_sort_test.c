/** @file cycle_sort_test.c
 *  @brief The C cycle sort: sorted output, minimal writes, traces, duplicates and errors. */
#include <datamunge/algorithms/cycle_sort.h>

#include "../check.h"

int main(void) {
  int a[] = {3, 1, 2, 2, 0};
  datamunge_algorithms_CycleSortWork w;
  CHECK_OK(datamunge_algorithms_cycle_sort(a, 5, &w));
  CHECK(a[0] == 0 && a[1] == 1 && a[2] == 2 && a[3] == 2 && a[4] == 3);
  CHECK(w.outer_starts == 4 && w.array_writes == 2);
  size_t bound = 0;
  const int b[] = {3, 1, 2, 2, 0};
  CHECK_OK(datamunge_algorithms_cycle_sort_write_lower_bound(b, 5, &bound));
  CHECK(bound == 2 && w.array_writes == bound); /* cycle sort meets the misplaced-element bound */
  CHECK_OK(datamunge_algorithms_cycle_sort(NULL, 0, NULL));

  datamunge_algorithms_CycleSortTrace t;
  const int c[] = {2, 0, 1};
  CHECK_OK(datamunge_algorithms_cycle_sort_trace(c, 3, 0, &t));
  CHECK(t.output[0] == 0 && t.output[1] == 1 && t.output[2] == 2);
  CHECK(t.original_indices[0] == 1 && t.original_indices[1] == 2 && t.original_indices[2] == 0);
  CHECK(t.placement_count == 3 && t.placements[0].target == 2 && t.placements[0].value == 2);
  CHECK(t.placements[2].closes_cycle && t.work.cycle_count == 1);
  datamunge_algorithms_CycleSortTrace_free(&t);
  CHECK(t.input == NULL);
  CHECK_STATUS(datamunge_algorithms_cycle_sort_trace(c, 3, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cycle_sort: complete trace element cap exceeded");
  return check_finish();
}
