/** @file samplesort_test.c
 *  @brief The C samplesort kernels: sortedness, counters, traces, fallbacks, workload and errors. */
#include <datamunge/algorithms/samplesort.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

static int sorted_i32(const int* a, size_t n) {
  for (size_t i = 1; i < n; ++i)
    if (a[i] < a[i - 1]) return 0;
  return 1;
}

int main(void) {
  /* Workload, sorted with a full trace. */
  enum { N = 2000 };
  int* a = (int*)datamunge_alloc(N * sizeof(int));
  CHECK_OK(datamunge_algorithms_samplesort_example_values(N, 21, 1000000, a));
  int ok = 1;
  long long sum_before = 0, sum_after = 0;
  for (size_t i = 0; i < N; ++i) {
    ok &= a[i] >= 0 && a[i] < 1000000;
    sum_before += a[i];
  }
  CHECK(ok);
  datamunge_algorithms_SampleSortOptions o = datamunge_algorithms_SampleSortOptions_default();
  o.max_trace_entries = 0;
  datamunge_algorithms_SampleSortRun_i32 r;
  CHECK_OK(datamunge_algorithms_samplesort_run_i32(a, N, o, 1, &r));
  for (size_t i = 0; i < N; ++i) sum_after += a[i];
  CHECK(sorted_i32(a, N) && sum_before == sum_after);
  CHECK(r.comparisons == r.sample_comparisons + r.splitter_comparisons + r.leaf_comparisons);
  CHECK(r.sample_reads == 24 * r.partitions && r.partitions >= 1);
  CHECK(r.steps_size > 0 && r.steps[0].stage == DATAMUNGE_ALGORITHMS_SAMPLESORT_PARTITION);
  CHECK(r.steps[0].before_size == N && r.steps[0].sample_size == 24 && r.steps[0].splitters_size == 7);
  size_t total = 0;
  for (size_t b = 0; b < r.steps[0].bucket_sizes_size; ++b) total += r.steps[0].bucket_sizes[b];
  CHECK(total == N && r.steps[0].bucket_sizes_size == 8);
  CHECK(r.classification_writes >= 2 * (size_t)N);
  datamunge_algorithms_SampleSortRun_i32_free(&r);
  datamunge_algorithms_SampleSortRun_i32_free(NULL);
  datamunge_free(a);

  /* All-equal keys: one partition whose whole bucket falls back to merge sort. */
  int same[100];
  for (int i = 0; i < 100; ++i) same[i] = 7;
  CHECK_OK(datamunge_algorithms_samplesort_run_i32(same, 100, datamunge_algorithms_SampleSortOptions_default(), 1, &r));
  CHECK(r.partitions == 1 && r.fallbacks == 1);
  CHECK(r.steps_size == 2 && r.steps[1].stage == DATAMUNGE_ALGORITHMS_SAMPLESORT_WHOLE_BUCKET_FALLBACK);
  datamunge_algorithms_SampleSortRun_i32_free(&r);

  /* Small inputs use insertion sort; NULL out without capture. */
  double d[5] = {3, -1, 2.5, -0.0, 10};
  CHECK_OK(datamunge_algorithms_samplesort_run_f64(d, 5, datamunge_algorithms_SampleSortOptions_default(), 0, NULL));
  CHECK(d[0] == -1 && d[2] == 2.5 && d[4] == 10);
  uint64_t u[3] = {UINT64_MAX, 0, 5};
  datamunge_algorithms_SampleSortRun_u64 ru;
  CHECK_OK(datamunge_algorithms_samplesort_run_u64(u, 3, datamunge_algorithms_SampleSortOptions_default(), 1, &ru));
  CHECK(u[0] == 0 && u[2] == UINT64_MAX && ru.leaf_comparisons == ru.comparisons && ru.steps_size == 1);
  CHECK(ru.steps[0].stage == DATAMUNGE_ALGORITHMS_SAMPLESORT_INSERTION);
  datamunge_algorithms_SampleSortRun_u64_free(&ru);

  /* Depth limit 1: partition, then depth fallbacks. */
  float f[200];
  for (int i = 0; i < 200; ++i) f[i] = (float)((i * 37) % 200);
  o = datamunge_algorithms_SampleSortOptions_default();
  o.depth_limit = 1;
  datamunge_algorithms_SampleSortRun_f32 rf;
  CHECK_OK(datamunge_algorithms_samplesort_run_f32(f, 200, o, 0, &rf));
  ok = 1;
  for (int i = 0; i < 200; ++i) ok &= f[i] == (float)i;
  CHECK(ok && rf.maximum_depth <= 1 && rf.steps == NULL);
  datamunge_algorithms_SampleSortRun_f32_free(&rf);

  /* Errors. */
  int three[3] = {3, 2, 1};
  o = datamunge_algorithms_SampleSortOptions_default();
  o.max_comparisons = 1;
  CHECK_STATUS(datamunge_algorithms_samplesort_run_i32(three, 3, o, 0, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "samplesort: comparison policy");
  double bad[1] = {NAN};
  CHECK_STATUS(datamunge_algorithms_samplesort_run_f64(bad, 1, datamunge_algorithms_SampleSortOptions_default(), 0, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "samplesort: finite keys required");
  o = datamunge_algorithms_SampleSortOptions_default();
  o.depth_limit = 0;
  CHECK_STATUS(datamunge_algorithms_samplesort_run_i32(three, 3, o, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "samplesort: depth policy");
  o = datamunge_algorithms_SampleSortOptions_default();
  o.max_keys = 2;
  CHECK_STATUS(datamunge_algorithms_samplesort_run_i32(three, 3, o, 0, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "samplesort: input/work capacity");
  o.max_keys = 0;
  o.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_samplesort_run_i32(three, 3, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "samplesort: trace policy");
  CHECK_STATUS(datamunge_algorithms_samplesort_example_values(11, 1, 10, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "samplesort: workload capacity");
  return check_finish();
}
