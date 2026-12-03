/** @file uniform_binary_search_test.c
 *  @brief The C uniform binary search: schedules, probes, rightmost matches and errors. */
#include <datamunge/algorithms/uniform_binary_search.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  int t[DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS];
  size_t k = 0;
  CHECK_OK(datamunge_algorithms_uniform_search_table(5, t, &k));
  CHECK(k == 3 && t[0] == 4 && t[1] == 2 && t[2] == 1);
  CHECK_OK(datamunge_algorithms_uniform_search_table(0, t, &k));
  CHECK(k == 0);
  CHECK_OK(datamunge_algorithms_uniform_search_table(INT_MAX, t, &k));
  CHECK(k == 31 && t[0] == 1 << 30);
  CHECK_STATUS(datamunge_algorithms_uniform_search_table(-1, t, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative search size");

  datamunge_algorithms_UniformSearchWork w;
  const int32_t a[] = {1, 2, 2, 5, 7};
  CHECK_OK(datamunge_algorithms_uniform_search_table(5, t, &k));
  CHECK_OK(datamunge_algorithms_uniform_binary_search_work_i32(a, 5, 2, t, k, &w));
  CHECK(w.index == 2 && w.probe_count == 3);
  /* probe 3 (5 > 2, reject), probe 1 (accept), probe 2 (accept), equality check. */
  CHECK(w.probes[0].probe == 3 && !w.probes[0].accepted && w.probes[1].after == 1 && w.probes[2].after == 2);
  CHECK(w.comparisons == 4);
  CHECK_OK(datamunge_algorithms_uniform_binary_search_work_i32(a, 5, 0, t, k, &w));
  CHECK(w.index == SIZE_MAX && w.comparisons == 3);

  const double d[] = {-1.5, 0.0, 2.5};
  CHECK_OK(datamunge_algorithms_uniform_search_table(3, t, &k));
  CHECK_OK(datamunge_algorithms_uniform_binary_search_work_f64(d, 3, 2.5, t, k, &w));
  CHECK(w.index == 2);
  CHECK_STATUS(datamunge_algorithms_uniform_binary_search_work_f64(d, 3, NAN, t, k, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonfinite key");
  CHECK_STATUS(datamunge_algorithms_uniform_binary_search_work_f64(d, 1, 0.0, t, k, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "search schedule");
  const int64_t u[] = {3, 1};
  CHECK_OK(datamunge_algorithms_uniform_search_table(2, t, &k));
  CHECK_STATUS(datamunge_algorithms_uniform_binary_search_work_i64(u, 2, 1, t, k, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unsorted search input");
  const float f[] = {1.0f};
  CHECK_OK(datamunge_algorithms_uniform_search_table(1, t, &k));
  CHECK_OK(datamunge_algorithms_uniform_binary_search_work_f32(f, 1, 1.0f, t, k, &w));
  CHECK(w.index == 0);
  CHECK_OK(datamunge_algorithms_uniform_binary_search_work_f32(NULL, 0, 1.0f, NULL, 0, &w));
  CHECK(w.index == SIZE_MAX && w.probe_count == 0);
  return check_finish();
}
