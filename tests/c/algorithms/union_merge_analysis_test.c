/** @file union_merge_analysis_test.c
 *  @brief C tests for the overlapping-run generator. */
#include <datamunge/algorithms/union_merge_analysis.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  int out[5 * 100];
  CHECK_OK(datamunge_algorithms_union_overlap_lists(20, 5, 100, 1, out));
  int sorted = 1, in_range = 1;
  for (int r = 0; r < 5; ++r)
    for (int j = 0; j < 100; ++j) {
      const int v = out[r * 100 + j];
      if (v < 0 || v >= 20) in_range = 0;
      if (j && out[r * 100 + j - 1] > v) sorted = 0;
    }
  CHECK(sorted && in_range);
  /* one key from seed 1: (1103515245 + 12345) mod 2^31 = 1103527590; mod 1000 = 590 */
  int one;
  CHECK_OK(datamunge_algorithms_union_overlap_lists(1000, 1, 1, 1, &one));
  CHECK(one == 590);
  CHECK_OK(datamunge_algorithms_union_overlap_lists(5, 0, 100, 1, NULL));
  CHECK_STATUS(datamunge_algorithms_union_overlap_lists(0, 1, 1, 1, &one), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "overlap range");
  CHECK_STATUS(datamunge_algorithms_union_overlap_lists(5, 10001, 1, 1, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "overlap budget");
  CHECK_STATUS(datamunge_algorithms_union_overlap_lists(5, 2, 500001, 1, NULL), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
