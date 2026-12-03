/* C tests for datamunge/algorithms/timsort.h */
#include <datamunge/algorithms/timsort.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#include "../check.h"

int main(void) {
  int v[200];
  size_t i, ok = 1;
  datamunge_algorithms_TimsortRun_i32 r;
  for (i = 0; i < 200; ++i) v[i] = (int)((i * 7919) % 200);
  CHECK_OK(datamunge_algorithms_timsort_run_i32(v, 200, NULL, 0, &r));
  for (i = 0; i < 200; ++i) ok &= v[i] == (int)i;
  CHECK(ok);
  CHECK(r.minrun == 50 && r.merges > 0 && r.steps == NULL && r.buffer_copies > 0);
  datamunge_algorithms_TimsortRun_i32_free(&r);

  /* Sorted input: one natural run, n - 1 comparisons, no merges. */
  CHECK_OK(datamunge_algorithms_timsort_run_i32(v, 200, NULL, 1, &r));
  CHECK(r.natural_runs == 1 && r.comparisons == 199 && r.merges == 0 && r.step_count == 2);
  CHECK(strcmp(r.steps[0].action, "natural") == 0 && strcmp(r.steps[1].action, "push") == 0);
  CHECK(r.steps[1].stack_count == 1 && r.steps[1].stack_lengths[0] == 200 && r.steps[1].after[199] == 199);
  datamunge_algorithms_TimsortRun_i32_free(&r);
  datamunge_algorithms_TimsortRun_i32_free(NULL);

  double d[5] = {3, 2, 1, 4, 5};
  datamunge_algorithms_TimsortRun_f64 rd;
  CHECK_OK(datamunge_algorithms_timsort_run_f64(d, 5, NULL, 0, &rd));
  CHECK(d[0] == 1 && d[4] == 5 && rd.reversed_swaps == 1 && rd.minrun == 5);
  datamunge_algorithms_TimsortRun_f64_free(&rd);
  d[2] = INFINITY;
  CHECK_STATUS(datamunge_algorithms_timsort_run_f64(d, 5, NULL, 0, &rd), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Timsort finite keys");

  const int p[5] = {3, 2, 1, 4, 5};
  datamunge_algorithms_TimsortInputProfile prof;
  CHECK_OK(datamunge_algorithms_timsort_input_profile_i32(p, 5, NULL, &prof));
  CHECK(prof.run_count == 2 && prof.lengths[0] == 3 && prof.lengths[1] == 2 && prof.descending[0] && !prof.descending[1]);
  CHECK(prof.comparisons == 4);
  datamunge_algorithms_TimsortInputProfile_free(&prof);

  datamunge_algorithms_TimsortOptions o = datamunge_algorithms_TimsortOptions_default();
  int w[3] = {3, 2, 1};
  o.max_comparisons = 1;
  CHECK_STATUS(datamunge_algorithms_timsort_run_i32(w, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Timsort work");
  CHECK_STATUS(datamunge_algorithms_timsort_input_profile_i32(p, 5, &o, &prof), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Timsort profile comparisons");
  o = datamunge_algorithms_TimsortOptions_default();
  o.max_keys = 2;
  CHECK_STATUS(datamunge_algorithms_timsort_run_i32(w, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Timsort keys/index capacity");
  o = datamunge_algorithms_TimsortOptions_default();
  o.max_history_values = 5;
  CHECK_STATUS(datamunge_algorithms_timsort_run_i32(v, 200, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Timsort history");
  CHECK_OK(datamunge_algorithms_timsort_run_i32(NULL, 0, NULL, 1, &r));
  CHECK(r.minrun == 0 && r.step_count == 0);

  int* arrays = NULL;
  size_t count = 0, size = 0;
  CHECK_OK(datamunge_algorithms_timsort_example_arrays(&arrays, &count, &size));
  CHECK(count == 11 && size == 1000 && arrays[0] == 0 && arrays[999] == 999 && arrays[10 * 1000 + 500] != 500);
  {
    int buf[1000];
    datamunge_algorithms_TimsortRun_i32 rr;
    memcpy(buf, arrays + 10 * 1000, sizeof buf);
    CHECK_OK(datamunge_algorithms_timsort_run_i32(buf, 1000, NULL, 0, &rr));
    ok = 1;
    for (i = 0; i < 1000; ++i) ok &= buf[i] == (int)i;
    CHECK(ok);
    datamunge_algorithms_TimsortRun_i32_free(&rr);
  }
  datamunge_free(arrays);
  return check_finish();
}
