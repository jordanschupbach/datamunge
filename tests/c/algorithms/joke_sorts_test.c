/* C tests for datamunge/algorithms/joke_sorts.h */
#include "../check.h"
#include <datamunge/algorithms/joke_sorts.h>

static int sorted_i32(const int32_t* v, size_t n) {
  size_t i;
  for (i = 1; i < n; ++i)
    if (v[i] < v[i - 1]) return 0;
  return 1;
}

int main(void) {
  int32_t a[6] = {5, -1, 3, 3, 0, 9};
  int32_t b[30];
  double d[5] = {2.5, -1.0, 7.0, 0.0, 1e300};
  int64_t e[4] = {4, 3, 2, 1};
  uint64_t st = 1;
  size_t i;
  datamunge_algorithms_bogosort_i32(a, 6, 1, 5000000);
  CHECK(a[0] == -1 && a[1] == 0 && a[2] == 3 && a[3] == 3 && a[4] == 5 && a[5] == 9);
  for (i = 0; i < 30; ++i) b[i] = (int32_t)((i * 17) % 31);
  datamunge_algorithms_slowsort_i32(b, 18);
  CHECK(sorted_i32(b, 18));
  datamunge_algorithms_slowsort_f64(d, 5);
  CHECK(d[0] == -1.0 && d[1] == 0.0 && d[2] == 2.5 && d[3] == 7.0 && d[4] == 1e300);
  datamunge_algorithms_bogosort_i64(e, 4, 0, 100000);
  CHECK(e[0] == 1 && e[1] == 2 && e[2] == 3 && e[3] == 4);
  /* cap of zero shuffles leaves the input untouched */
  for (i = 0; i < 30; ++i) b[i] = (int32_t)(30 - i);
  datamunge_algorithms_bogosort_i32(b, 30, 7, 0);
  CHECK(b[0] == 30 && b[29] == 1);
  datamunge_algorithms_bogosort_i32(b, 0, 7, 10);
  datamunge_algorithms_slowsort_i32(b, 1);
  CHECK(b[0] == 30);
  /* xorshift64 first output from state 1 */
  CHECK(datamunge_algorithms_joke_rng_next(&st) == 0x40822041ULL);
  return check_finish();
}
