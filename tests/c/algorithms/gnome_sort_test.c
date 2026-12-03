/** @file gnome_sort_test.c
 *  @brief C tests for datamunge/algorithms/gnome_sort.h. */
#include <datamunge/algorithms/gnome_sort.h>

#include "../check.h"

int main(void) {
  int a[5] = {3, 1, 2, 1, 0};
  datamunge_algorithms_gnome_sort(a, 5);
  CHECK(a[0] == 0 && a[1] == 1 && a[2] == 1 && a[3] == 2 && a[4] == 3);
  datamunge_algorithms_gnome_sort(NULL, 0);

  const int in[4] = {2, 1, 2, 1};
  datamunge_algorithms_GnomeSortRun r;
  CHECK_OK(datamunge_algorithms_gnome_sort_run(in, 4, &r));
  CHECK(r.count == 4 && r.output[0] == 1 && r.output[3] == 2);
  CHECK(r.original_indices[0] == 1 && r.original_indices[1] == 3 && r.original_indices[2] == 0 && r.original_indices[3] == 2);
  CHECK(r.work.swaps == 3 && r.work.forward_steps == r.work.swaps + 4 && r.work.visits == r.work.forward_steps + r.work.backward_steps);
  datamunge_algorithms_GnomeSortRun_free(&r);

  datamunge_algorithms_GnomeSortTrace t;
  CHECK_OK(datamunge_algorithms_gnome_sort_trace(in, 4, 0, &t));
  CHECK(t.event_count == t.run.work.visits + 2);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_GNOME_SORT_INITIAL && t.events[t.event_count - 1].index_after == 4);
  CHECK(t.events[2].compared && t.events[2].swapped && t.events[2].left == 2 && t.events[2].right == 1);
  datamunge_algorithms_GnomeSortTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_gnome_sort_trace(in, 4, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "gnome sort: complete record quota/capacity exceeded");

  datamunge_algorithms_AdjacentSortInputs f;
  CHECK_OK(datamunge_algorithms_adjacent_sort_inputs(4, 0, &f));
  CHECK(f.ascending[3] == 3 && f.descending[0] == 3 && f.adjacent_inversion[1] == 2 && f.adjacent_inversion[2] == 1);
  CHECK(f.last_minimum[0] == 1 && f.last_minimum[3] == 0);
  datamunge_algorithms_AdjacentSortInputs_free(&f);
  CHECK_STATUS(datamunge_algorithms_adjacent_sort_inputs(4, 15, &f), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "adjacent sort inputs: whole four-array quota exceeded");
  return check_finish();
}
