/** @file quicksort_test.c
 *  @brief C tests for counted quicksort (quicksort.h). */
#include <datamunge/algorithms/quicksort.h>

#include "../check.h"

int main(void) {
  int64_t a[40];
  for (int i = 0; i < 40; ++i) a[i] = (i * 17) % 23 - 11;
  uint64_t cmp = 0;
  CHECK_OK(datamunge_algorithms_quicksort(a, 40, &cmp));
  int sorted = 1;
  for (int i = 1; i < 40; ++i) sorted &= a[i - 1] <= a[i];
  CHECK(sorted && cmp > 0);

  /* Three keys use the insertion cutoff only: one record covering the whole range. */
  int64_t b[] = {3, 1, 2};
  const datamunge_algorithms_QuicksortOptions o = {0, 0};
  datamunge_algorithms_QuicksortResult r;
  CHECK_OK(datamunge_algorithms_quicksort_sort(b, 3, &o, true, &r));
  CHECK(b[0] == 1 && b[1] == 2 && b[2] == 3);
  CHECK(r.step_count == 1 && r.steps[0].insertion && r.steps[0].pivot_index == 3 && r.partitions == 0);
  CHECK(r.comparisons == 3 && r.max_depth == 1 && r.operations == r.comparisons + r.swaps + r.writes);
  datamunge_algorithms_QuicksortResult_free(&r);

  /* Seventeen keys take one partition. */
  int64_t c[17];
  for (int i = 0; i < 17; ++i) c[i] = 16 - i;
  CHECK_OK(datamunge_algorithms_quicksort_sort(c, 17, &o, true, &r));
  CHECK(r.partitions == 1 && !r.steps[0].insertion && r.steps[0].hi == 17);
  CHECK(c[0] == 0 && c[16] == 16);
  datamunge_algorithms_QuicksortResult_free(&r);

  /* Empty and single inputs do nothing. */
  CHECK_OK(datamunge_algorithms_quicksort_sort(c, 1, &o, true, &r));
  CHECK(r.max_depth == 0 && r.step_count == 0);

  const datamunge_algorithms_QuicksortOptions tiny = {5, 0};
  int64_t d[] = {5, 4, 3, 2, 1};
  CHECK_STATUS(datamunge_algorithms_quicksort_sort(d, 5, &tiny, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quicksort: work policy");
  const datamunge_algorithms_QuicksortOptions hist = {0, 3};
  int64_t e[] = {5, 4, 3};
  CHECK_STATUS(datamunge_algorithms_quicksort_sort(e, 3, &hist, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quicksort: history policy");
  CHECK(r.steps == NULL);

  const size_t sizes[] = {0, 1, 64};
  datamunge_algorithms_QuicksortScaling rows[3];
  CHECK_OK(datamunge_algorithms_quicksort_scaling(sizes, 3, 20240927, 1000000, rows));
  CHECK(rows[0].comparisons == 0 && rows[0].reference == 0.0 && rows[1].reference == 0.0);
  CHECK(rows[2].size == 64 && rows[2].reference == 384.0 && rows[2].comparisons > 0);
  CHECK_STATUS(datamunge_algorithms_quicksort_scaling(sizes, 3, 1, 10, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quicksort_scaling: key policy");
  return check_finish();
}
