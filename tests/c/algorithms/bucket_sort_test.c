/* C tests for datamunge/algorithms/bucket_sort.h. */
#include "../check.h"

#include <datamunge/algorithms/bucket_sort.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

int main(void) {
  int a[] = {5, -3, 9, 0, 5, INT_MIN, INT_MAX, 2};
  CHECK_OK(datamunge_algorithms_bucket_sort(a, 8));
  int sorted = 1;
  for (int i = 1; i < 8; ++i) sorted &= a[i - 1] <= a[i];
  CHECK(sorted && a[0] == INT_MIN && a[7] == INT_MAX);
  CHECK_OK(datamunge_algorithms_bucket_sort(NULL, 0));

  size_t idx = 99;
  CHECK_OK(datamunge_algorithms_bucket_sort_index(5, 0, 9, 10, &idx));
  CHECK(idx == 5);
  CHECK_OK(datamunge_algorithms_bucket_sort_index(INT_MAX, INT_MIN, INT_MAX, 4, &idx));
  CHECK(idx == 3);
  CHECK_STATUS(datamunge_algorithms_bucket_sort_index(10, 0, 9, 10, &idx), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bucket sort requires a positive bucket count and an in-range value");
  CHECK_STATUS(datamunge_algorithms_bucket_sort_index(1, 0, 9, 0, &idx), DATAMUNGE_INVALID_ARGUMENT);

  /* Collision input: 0, 3, 2, 1, 20; buckets of 5 over [0,20]. */
  int* c = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_bucket_sort_collision_input(3, true, &c, &n));
  CHECK(n == 5 && c[0] == 0 && c[1] == 3 && c[3] == 1 && c[4] == 20);
  datamunge_algorithms_BucketSortTrace t;
  CHECK_OK(datamunge_algorithms_bucket_sort_trace(c, n, &t));
  CHECK(!t.shortcut && t.bucket_count == 5 && t.span == 21 && t.minimum == 0 && t.maximum == 20);
  CHECK(t.output[0] == 0 && t.output[1] == 1 && t.output[2] == 2 && t.output[3] == 3 && t.output[4] == 20);
  CHECK(t.input[1] == 3);
  CHECK(t.buckets[0].size == 4 && t.buckets[0].shifts == 3 && t.buckets[4].size == 1);
  CHECK(t.scattered[t.buckets[0].offset + 1] == 3);
  CHECK(t.nonempty_buckets == 2 && t.max_occupancy == 4 && t.occupancy_square_sum == 17);
  CHECK(t.shifts == 3 && t.placements == 3 && t.key_comparisons == 6);
  CHECK(t.bucket_of_input[4] == 4 && t.bucket_of_input[0] == 0);
  datamunge_algorithms_BucketSortTrace_free(&t);
  datamunge_free(c);
  CHECK_STATUS(datamunge_algorithms_bucket_sort_collision_input((size_t)1 << 20, true, &c, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "bucket sort collision endpoint does not fit int");

  const int same[] = {4, 4, 4};
  CHECK_OK(datamunge_algorithms_bucket_sort_trace(same, 3, &t));
  CHECK(t.shortcut && t.bucket_count == 0 && t.buckets == NULL && t.output[2] == 4 && t.span == 1);
  datamunge_algorithms_BucketSortTrace_free(&t);
  CHECK_OK(datamunge_algorithms_bucket_sort_trace(NULL, 0, &t));
  CHECK(t.shortcut && t.span == 0 && t.size == 0);
  datamunge_algorithms_BucketSortTrace_free(&t);

  int u[200], cl[200], u2[200], cl2[200];
  CHECK_OK(datamunge_algorithms_bucket_sort_workloads(200, 1, u, cl));
  CHECK_OK(datamunge_algorithms_bucket_sort_workloads(200, 1, u2, cl2));
  int ok = cl[0] == 0 && cl[1] == 999;
  for (int i = 0; i < 200; ++i) ok &= u[i] >= 0 && u[i] <= 999 && cl[i] >= 0 && cl[i] <= 999 && u[i] == u2[i] && cl[i] == cl2[i];
  for (int i = 2; i < 200; ++i) ok &= cl[i] > 470 && cl[i] < 530;
  CHECK(ok);
  return check_finish();
}
