/** @file bead_sort_test.c
 *  @brief Verify partition transposition and the individual ticks of bead sort. */
#include <datamunge/algorithms/bead_sort.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  unsigned values[] = {3, 0, 2, 1};
  const unsigned expected_columns[] = {3, 2, 1}, sorted[] = {0, 1, 2, 3};
  unsigned* columns = NULL;
  size_t width = 0;
  CHECK_OK(datamunge_algorithms_conjugate_partition(values, 4, &columns, &width));
  CHECK(width == 3 && memcmp(columns, expected_columns, sizeof expected_columns) == 0);
  datamunge_free(columns);

  datamunge_algorithms_BeadFall fall = {0};
  CHECK_OK(datamunge_algorithms_bead_sort_gravity(values, 4, &fall));
  const unsigned char before[] = {1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0};
  const unsigned char after[] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1};
  CHECK(fall.rows == 4 && fall.cols == 3);
  CHECK(fall.before && memcmp(fall.before, before, sizeof before) == 0);
  CHECK(fall.after && memcmp(fall.after, after, sizeof after) == 0);
  CHECK(fall.ticks == 3 && fall.bead_moves == 7);
  CHECK(fall.moves_per_tick && fall.moves_per_tick[0] == 4 && fall.moves_per_tick[1] == 2 &&
        fall.moves_per_tick[2] == 1);
  datamunge_algorithms_BeadFall_free(&fall);
  CHECK(fall.after == NULL && fall.ticks == 0);

  CHECK_OK(datamunge_algorithms_bead_sort(values, 4));
  CHECK(memcmp(values, sorted, sizeof sorted) == 0);
  CHECK_OK(datamunge_algorithms_bead_sort(NULL, 0));

  const unsigned zeros[] = {0, 0};
  CHECK_OK(datamunge_algorithms_bead_sort_gravity(zeros, 2, &fall));
  CHECK(fall.rows == 2 && fall.cols == 0 && fall.ticks == 0);
  datamunge_algorithms_BeadFall_free(&fall);

  const unsigned too_large[] = {100000000u, 0};
  CHECK_STATUS(datamunge_algorithms_bead_sort_gravity(too_large, 2, &fall), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bead_sort_gravity: grid larger than 1e8 cells");
  return check_finish();
}
