/** @file counting_sort_test.c
 *  @brief The C counting sort: stable order, bucket boundaries, traces, budgets and errors. */
#include <datamunge/algorithms/counting_sort.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  int64_t a[] = {2, -1, 2};
  CHECK_OK(datamunge_algorithms_counting_sort(a, 3));
  CHECK(a[0] == -1 && a[1] == 2 && a[2] == 2);
  CHECK_OK(datamunge_algorithms_counting_sort(NULL, 0));

  int64_t b[] = {5, 1, 9};
  CHECK_STATUS(datamunge_algorithms_counting_sort_range(b, 3, 2, 9), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "counting_sort: key outside range");
  CHECK(b[0] == 5 && b[1] == 1 && b[2] == 9);
  CHECK_STATUS(datamunge_algorithms_counting_sort_range(NULL, 0, 3, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "counting_sort: inverted range");
  int64_t c[] = {INT64_MIN, INT64_MAX};
  CHECK_STATUS(datamunge_algorithms_counting_sort(c, 2), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "counting_sort: hard bucket ceiling exceeded");
  int64_t d[] = {INT64_MAX, INT64_MAX - 2, INT64_MAX - 1};
  CHECK_OK(datamunge_algorithms_counting_sort(d, 3));
  CHECK(d[0] == INT64_MAX - 2 && d[2] == INT64_MAX);

  datamunge_algorithms_CountingSortAnalysis an;
  const int64_t e[] = {2, 0, 2};
  CHECK_OK(datamunge_algorithms_counting_sort_analyze_range(e, 3, 0, 3, 1000000, &an));
  CHECK(an.size == 3 && an.buckets == 4);
  CHECK(an.counts[0] == 1 && an.counts[1] == 0 && an.counts[2] == 2 && an.counts[3] == 0);
  CHECK(an.ends[0] == 1 && an.ends[1] == 1 && an.ends[2] == 3 && an.ends[3] == 3);
  CHECK(an.starts[2] == 1);
  CHECK(an.original_indices[0] == 1 && an.original_indices[1] == 0 && an.original_indices[2] == 2);
  CHECK(an.work.range_items == 0 && an.work.prefix_steps == 4);
  datamunge_algorithms_CountingSortAnalysis_free(&an);
  CHECK(an.output == NULL);

  CHECK_OK(datamunge_algorithms_counting_sort_analyze(e, 3, 0, &an));
  CHECK(an.min_value == 0 && an.max_value == 2 && an.work.range_items == 3);
  datamunge_algorithms_CountingSortAnalysis_free(&an);
  CHECK_STATUS(datamunge_algorithms_counting_sort_analyze(e, 3, 2, &an), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "counting_sort: bucket budget exceeded");
  CHECK(an.output == NULL && an.counts == NULL);
  CHECK_OK(datamunge_algorithms_counting_sort_analyze_range(NULL, 0, -4, 7, 1, &an));
  CHECK(an.min_value == -4 && an.max_value == 7 && an.buckets == 0 && an.size == 0);
  datamunge_algorithms_CountingSortAnalysis_free(&an);

  datamunge_algorithms_CountingSortTrace t;
  CHECK_OK(datamunge_algorithms_counting_sort_trace(e, 3, 0, 2, 3, 3, &t));
  CHECK(t.placements[0].input_index == 2 && t.placements[0].cursor_before == 3 && t.placements[0].output_index == 2);
  CHECK(t.placements[2].output_index == 1);
  datamunge_algorithms_CountingSortTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_counting_sort_trace(e, 3, 0, 2, 3, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "counting_sort: complete placement budget exceeded");
  CHECK(t.placements == NULL);
  datamunge_algorithms_CountingSortTrace_free(NULL);
  return check_finish();
}
