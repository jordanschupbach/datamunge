/** @file quickselect_test.c
 *  @brief C tests for quickselect (quickselect.h). */
#include <datamunge/algorithms/quickselect.h>

#include "../check.h"

int main(void) {
  const int64_t a[] = {9, 3, 7, 1, 1, 5, 2, 8, 6, 4};
  for (size_t k = 0; k < 10; ++k) {
    static const int64_t sorted[] = {1, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    int64_t v = -1, w = -1;
    CHECK_OK(datamunge_algorithms_quickselect(a, 10, k, &v));
    CHECK_OK(datamunge_algorithms_quickselect_mom(a, 10, k, &w));
    CHECK(v == sorted[k] && w == sorted[k]);
  }
  /* Median of three on {3,1,2}: 3 comparisons pick pivot 2; one partition finds rank 1. */
  const int64_t b[] = {3, 1, 2};
  const datamunge_algorithms_QuickselectOptions o = {false, 0, 0};
  datamunge_algorithms_QuickselectResult r;
  CHECK_OK(datamunge_algorithms_quickselect_trace(b, 3, 1, &o, &r));
  CHECK(r.value == 2 && r.partitions == 1 && r.step_count == 1);
  CHECK(r.steps[0].pivot == 2 && r.steps[0].equal_begin == 1 && r.steps[0].equal_end == 2);
  CHECK(r.step_values[0] == 1 && r.step_values[1] == 2 && r.step_values[2] == 3);
  CHECK(r.operations == r.comparisons + r.swaps + r.writes);
  datamunge_algorithms_QuickselectResult_free(&r);

  /* All-equal keys stop in one equal band. */
  const int64_t c[] = {2, 2, 2};
  CHECK_OK(datamunge_algorithms_quickselect_run(c, 3, 1, &o, &r));
  CHECK(r.value == 2 && r.partitions == 1 && r.swaps == 0);
  datamunge_algorithms_QuickselectResult_free(&r);

  int64_t v;
  CHECK_STATUS(datamunge_algorithms_quickselect(a, 10, 10, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quickselect: empty input or invalid rank");
  const datamunge_algorithms_QuickselectOptions tiny = {false, 2, 0};
  CHECK_STATUS(datamunge_algorithms_quickselect_run(b, 3, 1, &tiny, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickselect: work policy");
  const datamunge_algorithms_QuickselectOptions hist = {false, 0, 3};
  CHECK_STATUS(datamunge_algorithms_quickselect_trace(b, 3, 1, &hist, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickselect: history policy");
  CHECK(r.values == NULL);

  const size_t sizes[] = {10, 25};
  datamunge_algorithms_QuickselectScaling rows[2];
  CHECK_OK(datamunge_algorithms_quickselect_scaling(sizes, 2, 3, 20240727, 1000000, rows));
  CHECK(rows[0].size == 10 && rows[1].trials == 3 && rows[1].comparisons > 0 && rows[1].bfprt_comparisons > 0);
  CHECK_STATUS(datamunge_algorithms_quickselect_scaling(sizes, 2, 0, 1, 0, rows), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_quickselect_scaling(sizes, 2, 2, 1, 69, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickselect_scaling: key policy");
  return check_finish();
}
