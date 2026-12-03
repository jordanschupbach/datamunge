/* C tests for datamunge/algorithms/stooge_sort.h */
#include <datamunge/algorithms/stooge_sort.h>

#include "../check.h"

int main(void) {
  int v[3] = {3, 2, 1};
  datamunge_algorithms_StoogeSortRun_i32 r;
  CHECK_OK(datamunge_algorithms_stooge_sort_run_i32(v, 3, NULL, 0, &r));
  CHECK(v[0] == 1 && v[1] == 2 && v[2] == 3);
  CHECK(r.comparisons == 4 && r.swaps == 1 && r.steps == NULL); /* root swap 3<->1, then three sorted 2-key children */
  datamunge_algorithms_StoogeSortRun_i32_free(&r);

  double d[5] = {5, -1, 4, 0, 2};
  datamunge_algorithms_StoogeSortRun_f64 t;
  CHECK_OK(datamunge_algorithms_stooge_sort_run_f64(d, 5, NULL, 1, &t));
  CHECK(d[0] == -1 && d[1] == 0 && d[2] == 2 && d[3] == 4 && d[4] == 5);
  CHECK(t.step_count == t.comparisons);
  CHECK(t.steps[t.step_count - 1].first == 0 && t.steps[t.step_count - 1].last == 4 && t.steps[t.step_count - 1].depth == 0);
  CHECK(t.steps[t.step_count - 1].after[4] == 5);
  datamunge_algorithms_StoogeSortRun_f64_free(&t);
  datamunge_algorithms_StoogeSortRun_f64_free(NULL);

  d[2] = NAN;
  CHECK_STATUS(datamunge_algorithms_stooge_sort_run_f64(d, 5, NULL, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stooge: finite floating keys");
  datamunge_algorithms_StoogeSortOptions o = datamunge_algorithms_StoogeSortOptions_default();
  CHECK(o.max_keys == 1000000 && o.max_comparisons == 20000000);
  o.max_comparisons = 3;
  v[0] = 3; v[2] = 1;
  CHECK_STATUS(datamunge_algorithms_stooge_sort_run_i32(v, 3, &o, 0, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "stooge: comparisons");
  o = datamunge_algorithms_StoogeSortOptions_default();
  o.max_keys = 2;
  CHECK_STATUS(datamunge_algorithms_stooge_sort_run_i32(v, 3, &o, 0, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "stooge: keys");
  o = datamunge_algorithms_StoogeSortOptions_default();
  o.max_history_values = 7;
  CHECK_STATUS(datamunge_algorithms_stooge_sort_run_i32(v, 3, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "stooge: history");

  uint64_t u[4] = {UINT64_MAX, 0, 7, 7};
  CHECK_OK(datamunge_algorithms_stooge_sort_run_u64(u, 4, NULL, 0, NULL));
  CHECK(u[0] == 0 && u[1] == 7 && u[3] == UINT64_MAX);
  CHECK_OK(datamunge_algorithms_stooge_sort_run_u64(u, 0, NULL, 0, NULL));
  return check_finish();
}
