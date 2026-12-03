/** @file library_sort_test.c
 *  @brief C tests for library sort. */
#include <datamunge/algorithms/library_sort.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  const int in[] = {5, INT_MIN, 3, 5, INT_MAX, 0};
  int v[6];
  datamunge_algorithms_LibrarySortWork w;
  CHECK_OK(datamunge_algorithms_library_sort_analyze(in, 6, v, &w));
  CHECK(v[0] == INT_MIN && v[1] == 0 && v[2] == 3 && v[3] == 5 && v[4] == 5 && v[5] == INT_MAX);
  CHECK(w.capacity == 14 && w.placements == 6 && w.output_slots == 14);
  const int one[] = {7};
  CHECK_OK(datamunge_algorithms_library_sort_analyze(one, 1, v, &w));
  CHECK(v[0] == 7 && w.capacity == 0 && w.placements == 0);

  datamunge_algorithms_LibrarySortTrace t;
  const int three[] = {2, 1, 1};
  CHECK_OK(datamunge_algorithms_library_sort_trace(three, 3, 0, &t));
  CHECK(t.capacity == 8 && t.shelf_count == 4 && t.insertion_count == 3);
  CHECK(t.insertions[0].kind == DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SEED && t.insertions[0].target == 4);
  CHECK(t.insertions[1].predecessor == -1 && t.insertions[1].kind == DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_DIRECT);
  CHECK(t.insertions[2].kind == DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_DIRECT && t.insertions[2].target == 1);
  CHECK(t.values[0] == 1 && t.values[2] == 2 && t.occupied[3 * 8 + 4] == 1 && t.slots[3 * 8 + 4] == 2);
  CHECK(t.captured_entries == 3 + 3 + 4 * 17);
  datamunge_algorithms_LibrarySortTrace_free(&t);
  CHECK(t.slots == NULL);
  const int shift[] = {5, 1, 3, 2};
  CHECK_OK(datamunge_algorithms_library_sort_trace(shift, 4, 0, &t));
  CHECK(t.values[0] == 1 && t.values[1] == 2 && t.values[2] == 3 && t.values[3] == 5);
  datamunge_algorithms_LibrarySortTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_library_sort_trace(three, 3, 50, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "library sort complete capture quota");
  CHECK_OK(datamunge_algorithms_library_sort_trace(one, 1, 0, &t));
  CHECK(t.shelf_count == 0 && t.values[0] == 7 && t.captured_entries == 1);
  datamunge_algorithms_LibrarySortTrace_free(&t);

  int* demo = NULL;
  CHECK_OK(datamunge_algorithms_library_sort_demo_input(40, 20240501u, &demo));
  int ok = 1;
  for (int i = 0; i < 40; ++i) ok &= demo[i] >= 0 && demo[i] < 100;
  CHECK(ok);
  datamunge_free(demo);
  CHECK_STATUS(datamunge_algorithms_library_sort_demo_input(SIZE_MAX, 1, &demo), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "library sort fixture geometry");
  datamunge_algorithms_LibrarySortTrace_free(NULL);
  return check_finish();
}
