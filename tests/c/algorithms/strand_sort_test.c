/* C tests for datamunge/algorithms/strand_sort.h */
#include <datamunge/algorithms/strand_sort.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  int v[5] = {3, 1, 4, 2, 5};
  datamunge_algorithms_StrandSortRun_i32 r;
  CHECK_OK(datamunge_algorithms_strand_sort_run_i32(v, 5, NULL, 1, &r));
  CHECK(v[0] == 1 && v[1] == 2 && v[2] == 3 && v[3] == 4 && v[4] == 5);
  /* strands: {3,4,5} rest {1,2}; then {1,2} */
  CHECK(r.strands == 2 && r.step_count == 2);
  CHECK(r.steps[0].strand_size == 3 && r.steps[0].strand[0] == 3 && r.steps[0].remaining_size == 2);
  CHECK(r.steps[1].merged_size == 5 && r.steps[1].merged[0] == 1);
  CHECK(r.extraction_comparisons == 4 + 1 && r.merge_comparisons == 2);
  datamunge_algorithms_StrandSortRun_i32_free(&r);
  datamunge_algorithms_StrandSortRun_i32_free(NULL);

  double d[4] = {2.0, 1.0, 2.0, -0.5};
  CHECK_OK(datamunge_algorithms_strand_sort_run_f64(d, 4, NULL, 0, NULL));
  CHECK(d[0] == -0.5 && d[1] == 1.0 && d[2] == 2.0 && d[3] == 2.0);
  d[1] = INFINITY;
  CHECK_STATUS(datamunge_algorithms_strand_sort_run_f64(d, 4, NULL, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "strand: finite floating keys");

  datamunge_algorithms_StrandSortOptions o = datamunge_algorithms_StrandSortOptions_default();
  CHECK(o.max_keys == 1000000 && o.max_history_values == 1000000);
  o.max_comparisons = 2;
  int w[3] = {3, 2, 1};
  CHECK_STATUS(datamunge_algorithms_strand_sort_run_i32(w, 3, &o, 0, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "strand: comparisons");
  CHECK(w[0] == 3 && w[2] == 1); /* unchanged on failure */
  o = datamunge_algorithms_StrandSortOptions_default();
  o.max_history_values = 4;
  CHECK_STATUS(datamunge_algorithms_strand_sort_run_i32(w, 3, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "strand: history");
  CHECK_OK(datamunge_algorithms_strand_sort_run_i32(w, 0, NULL, 1, &r));
  CHECK(r.strands == 0);

  int* arrays = NULL;
  size_t count = 0, size = 0, i, sorted = 1, sum = 0;
  CHECK_OK(datamunge_algorithms_strand_sort_example_arrays(&arrays, &count, &size));
  CHECK(count == 11 && size == 400);
  for (i = 0; i < size; ++i) sorted &= arrays[i] == (int)i; /* 0% shuffled */
  for (i = 0; i < size; ++i) sum += (size_t)arrays[10 * size + i];
  CHECK(sorted && sum == 399 * 400 / 2);
  datamunge_free(arrays);
  return check_finish();
}
