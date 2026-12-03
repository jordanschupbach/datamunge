/** @file pigeonhole_sort_test.c
 *  @brief C tests for pigeonhole sort (pigeonhole_sort.h). */
#include <datamunge/algorithms/pigeonhole_sort.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PigeonholeOptions defaults = {1000000, 1000000};
  int a[] = {3, 1, 3};
  datamunge_algorithms_PigeonholeTrace t;
  CHECK_OK(datamunge_algorithms_pigeonhole_sort_trace(a, 3, defaults, &t));
  CHECK(a[0] == 1 && a[1] == 3 && a[2] == 3);
  CHECK(t.run.has_range && t.run.minimum == 1 && t.run.maximum == 3 && t.run.holes == 3);
  CHECK(t.run.placements == 3 && t.run.scanned_holes == 3 && t.run.emitted == 3);
  CHECK(t.occupancy_count == 3 && t.occupancies[0] == 1 && t.occupancies[1] == 0 && t.occupancies[2] == 2);
  CHECK(t.placement_count == 3 && t.placements[2].hole == 2 && t.placements[2].count_after == 2);
  datamunge_algorithms_PigeonholeTrace_free(&t);

  int ext[] = {INT_MAX, INT_MAX - 1, INT_MAX};
  datamunge_algorithms_PigeonholeRun r;
  CHECK_OK(datamunge_algorithms_pigeonhole_sort(ext, 3, defaults, &r));
  CHECK(ext[0] == INT_MAX - 1 && ext[2] == INT_MAX && r.holes == 2);

  int one[] = {7};
  CHECK_OK(datamunge_algorithms_pigeonhole_sort(one, 1, defaults, &r));
  CHECK(!r.has_range && r.emitted == 0 && one[0] == 7);

  int wide[] = {INT_MIN, INT_MAX};
  CHECK_STATUS(datamunge_algorithms_pigeonhole_sort(wide, 2, defaults, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pigeonhole dense range policy");
  CHECK(wide[0] == INT_MIN && wide[1] == INT_MAX);
  int b[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_pigeonhole_sort_trace(b, 2, (datamunge_algorithms_PigeonholeOptions){0, 3}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pigeonhole history policy");
  CHECK(b[0] == 2 && t.placements == NULL);
  return check_finish();
}
