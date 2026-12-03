/** @file patience_sort_test.c
 *  @brief C tests for patience sort (patience_sort.h). */
#include <datamunge/algorithms/patience_sort.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  int a[] = {3, 1, 4, 1, 5, 9, 2, 6};
  CHECK_OK(datamunge_algorithms_patience_sort_i32(a, 8));
  const int want[] = {1, 1, 2, 3, 4, 5, 6, 9};
  int ok = 1;
  for (int i = 0; i < 8; ++i) ok &= a[i] == want[i];
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_patience_sort_i32(NULL, 0));

  int64_t b[] = {INT64_MAX, -5, INT64_MIN, 0};
  CHECK_OK(datamunge_algorithms_patience_sort_i64(b, 4));
  CHECK(b[0] == INT64_MIN && b[1] == -5 && b[2] == 0 && b[3] == INT64_MAX);
  double d[] = {2.5, -1.0, 0.5};
  CHECK_OK(datamunge_algorithms_patience_sort_f64(d, 3));
  CHECK(d[0] == -1.0 && d[1] == 0.5 && d[2] == 2.5);
  float f[] = {2.0f, 1.0f};
  CHECK_OK(datamunge_algorithms_patience_sort_f32(f, 2));
  CHECK(f[0] == 1.0f && f[1] == 2.0f);

  /* {2, 2, 1}: one pile (2 2 1 bottom to top); pile count = strictly increasing LIS = 1. */
  const int c[] = {2, 2, 1};
  datamunge_algorithms_PatienceTrace t;
  CHECK_OK(datamunge_algorithms_patience_sort_trace(c, 3, 0, &t));
  CHECK(t.pile_count == 1 && t.pile_offsets[0] == 0 && t.pile_offsets[1] == 3);
  CHECK(t.pile_values[0] == 2 && t.pile_values[2] == 1);
  CHECK(t.sorted[0] == 1 && t.sorted[1] == 2 && t.sorted[2] == 2);
  CHECK(t.extracted_piles[0] == 0 && t.extracted_piles[2] == 0);
  CHECK(t.deals[1].pile == 0 && t.deals[1].comparisons == 1 && t.deals[0].comparisons == 0);
  CHECK(t.tops_size == 3 && t.tops[t.deals[2].tops_offset] == 1);
  datamunge_algorithms_PatienceTrace_free(&t);

  /* {1, 2, 3}: three piles; deal k sees k+1 tops. */
  const int inc[] = {1, 2, 3};
  CHECK_OK(datamunge_algorithms_patience_sort_trace(inc, 3, 0, &t));
  CHECK(t.pile_count == 3 && t.tops_size == 6 && t.deals[2].tops_size == 3 && t.deals[2].pile == 2);
  CHECK(t.extracted_piles[0] == 0 && t.extracted_piles[1] == 1 && t.extracted_piles[2] == 2);
  datamunge_algorithms_PatienceTrace_free(&t);

  /* Cap: 3 deals + 6 tops + 3 values + 3 piles + 3 pops + 3 sorted = 21. */
  CHECK_OK(datamunge_algorithms_patience_sort_trace(inc, 3, 21, &t));
  datamunge_algorithms_PatienceTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_patience_sort_trace(inc, 3, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "patience history cap");
  CHECK(t.sorted == NULL);
  CHECK_OK(datamunge_algorithms_patience_sort_trace(NULL, 0, 0, &t));
  CHECK(t.size == 0 && t.pile_count == 0);
  datamunge_algorithms_PatienceTrace_free(&t);
  datamunge_algorithms_PatienceTrace_free(NULL);
  return check_finish();
}
