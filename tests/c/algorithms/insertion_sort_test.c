/* C tests for datamunge/algorithms/insertion_sort.h */
#include "../check.h"
#include <datamunge/algorithms/insertion_sort.h>

int main(void) {
  int a[] = {3, 1, 2, 1};
  const int in[] = {3, 1, 2, 1};
  datamunge_algorithms_InsertionSortRun r;
  datamunge_algorithms_InsertionSortTrace t;
  datamunge_algorithms_InsertionSortOptions none = {0, 0};
  datamunge_algorithms_InsertionSortOptions cap = {3, 0};
  datamunge_algorithms_InsertionSortOptions hcap = {0, 26};
  CHECK_OK(datamunge_algorithms_insertion_sort(a, 4));
  CHECK(a[0] == 1 && a[1] == 1 && a[2] == 2 && a[3] == 3);
  CHECK_OK(datamunge_algorithms_insertion_sort_run(in, 4, none, &r));
  CHECK(r.size == 4 && r.values[0] == 1 && r.values[3] == 3);
  /* stable: the first 1 (position 1) precedes the second (position 3) */
  CHECK(r.identities[0] == 1 && r.identities[1] == 3 && r.identities[2] == 2 && r.identities[3] == 0);
  CHECK(r.work.placements == 3 && r.work.shifts == 4 && r.work.comparisons == 6);
  datamunge_algorithms_InsertionSortRun_free(&r);
  CHECK_OK(datamunge_algorithms_insertion_sort_trace(in, 4, none, &t));
  CHECK(t.step_count == 3 && t.original[0] == 3);
  CHECK(t.steps[0].index == 1 && t.steps[0].key == 1 && t.steps[0].destination == 0 && t.steps[0].shifts == 1);
  CHECK(t.step_values[0] == 1 && t.step_values[1] == 3 && t.step_identities[0] == 1);
  datamunge_algorithms_InsertionSortTrace_free(&t);
  CHECK_OK(datamunge_algorithms_insertion_sort_trace(in, 0, none, &t));
  CHECK(t.step_count == 0 && t.run.size == 0);
  datamunge_algorithms_InsertionSortTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_insertion_sort_run(in, 4, cap, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "insertion complete input cap");
  CHECK_STATUS(datamunge_algorithms_insertion_sort_trace(in, 4, hcap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "insertion complete history cap");
  hcap.max_history_entries = 27;
  CHECK_OK(datamunge_algorithms_insertion_sort_trace(in, 4, hcap, &t));
  datamunge_algorithms_InsertionSortTrace_free(&t);
  return check_finish();
}
