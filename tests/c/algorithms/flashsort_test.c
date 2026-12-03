/** @file flashsort_test.c
 *  @brief C tests for datamunge/algorithms/flashsort.h. */
#include <datamunge/algorithms/flashsort.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

int main(void) {
  size_t m = 0;
  CHECK_OK(datamunge_algorithms_flashsort_class_count(1, &m));
  CHECK(m == 0);
  CHECK_OK(datamunge_algorithms_flashsort_class_count(3, &m));
  CHECK(m == 2);
  CHECK_OK(datamunge_algorithms_flashsort_class_count(100, &m));
  CHECK(m == 43);
  CHECK_STATUS(datamunge_algorithms_flashsort_class_count((size_t)INT_MAX + 1, &m), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Flashsort signed input length");

  CHECK_OK(datamunge_algorithms_flashsort_class_index_i32(5, 0, 10, 3, &m));
  CHECK(m == 1);
  CHECK_STATUS(datamunge_algorithms_flashsort_class_index_i32(11, 0, 10, 3, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Flashsort classifier domain");
  CHECK_OK(datamunge_algorithms_flashsort_class_index_f64(1e308, -1e308, 1e308, 5, &m)); /* scaled map */
  CHECK(m == 4);

  int a[] = {3, 1, 2};
  datamunge_algorithms_FlashsortWork w;
  CHECK_OK(datamunge_algorithms_flashsort_i32(a, 3, &w));
  CHECK(a[0] == 1 && a[1] == 2 && a[2] == 3 && !w.shortcut && w.class_count == 2);
  int b[] = {2, 0, 1};
  CHECK_OK(datamunge_algorithms_flashsort_i32(b, 3, &w));
  CHECK(w.insertion_shifts == 0 && w.insertion_placements == 2);

  double d[200];
  for (int i = 0; i < 200; ++i) d[i] = sin(i * 12.9898) * 43758.5453;
  CHECK_OK(datamunge_algorithms_flashsort_f64(d, 200, NULL));
  int sorted = 1;
  for (int i = 1; i < 200; ++i) sorted &= d[i - 1] <= d[i];
  CHECK(sorted);
  d[3] = NAN;
  CHECK_STATUS(datamunge_algorithms_flashsort_f64(d, 200, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Flashsort requires finite values");

  uint64_t u[] = {UINT64_MAX, 0, 5, UINT64_MAX - 1};
  CHECK_OK(datamunge_algorithms_flashsort_u64(u, 4, &w));
  CHECK(u[0] == 0 && u[1] == 5 && u[3] == UINT64_MAX);

  const int c[] = {2, 0, 1};
  datamunge_algorithms_FlashsortTrace_i32 t;
  CHECK_OK(datamunge_algorithms_flashsort_trace_i32(c, 3, 0, &t));
  CHECK(t.class_counts[0] == 2 && t.class_ends[0] == 2 && t.classified[0] == 0);
  CHECK(t.output[0] == 0 && t.output[2] == 2 && t.input[0] == 2 && t.minimum == 0 && t.maximum == 2);
  CHECK(t.move_count == t.work.permutation_writes);
  datamunge_algorithms_FlashsortTrace_i32_free(&t);
  CHECK_STATUS(datamunge_algorithms_flashsort_trace_i32(c, 3, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Flashsort complete capture budget");
  const int same[] = {4, 4};
  CHECK_OK(datamunge_algorithms_flashsort_trace_i32(same, 2, 4, &t));
  CHECK(t.work.shortcut && t.classified_size == 0 && t.class_size == 0 && t.size == 2);
  datamunge_algorithms_FlashsortTrace_i32_free(&t);

  const size_t counts[] = {1, 2, 3, 4, 5};
  datamunge_algorithms_FlashsortClassGroup* g = NULL;
  CHECK_OK(datamunge_algorithms_flashsort_class_groups(counts, 5, 2, 0, &g));
  CHECK(g[0].begin == 0 && g[0].end == 2 && g[0].count == 3 && g[1].end == 5 && g[1].count == 12);
  datamunge_free(g);
  CHECK_STATUS(datamunge_algorithms_flashsort_class_groups(counts, 5, 0, 0, &g), DATAMUNGE_INVALID_ARGUMENT);

  int* s = NULL;
  CHECK_OK(datamunge_algorithms_flashsort_uniform_sample(500, 11, -3, 3, &s));
  int ok = 1;
  for (int i = 0; i < 500; ++i) ok &= s[i] >= -3 && s[i] <= 3;
  CHECK(ok);
  datamunge_free(s);
  CHECK_STATUS(datamunge_algorithms_flashsort_uniform_sample(5, 11, 3, 2, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
