/** @file radix_sort_test.c
 *  @brief C tests for the signed byte-LSD radix sort (radix_sort.h). */
#include <datamunge/algorithms/radix_sort.h>

#include "../check.h"

int main(void) {
  int64_t a[] = {5, -1, INT64_MIN, 0, 5, INT64_MAX, -1};
  CHECK_OK(datamunge_algorithms_radix_sort(a, 7));
  CHECK(a[0] == INT64_MIN && a[1] == -1 && a[2] == -1 && a[3] == 0 && a[4] == 5 && a[6] == INT64_MAX);

  const int64_t b[] = {2, -1, 2};
  const datamunge_algorithms_RadixSortOptions o = {0, 0};
  datamunge_algorithms_RadixSortResult r;
  CHECK_OK(datamunge_algorithms_radix_sort_run(b, 3, &o, true, &r));
  CHECK(r.values[0] == -1 && r.values[1] == 2 && r.values[2] == 2);
  CHECK(r.origins[0] == 1 && r.origins[1] == 0 && r.origins[2] == 2); /* stable */
  CHECK(r.digit_reads == 48 && r.scatters == 24 && r.prefix_steps == 2048 && r.pass_count == 8);
  CHECK(r.passes[7].shift == 56 && r.passes[0].offsets[256] == 3);
  CHECK(r.pass_values[7 * 3] == -1 && r.pass_origins[7 * 3] == 1);
  datamunge_algorithms_RadixSortResult_free(&r);

  CHECK_OK(datamunge_algorithms_radix_sort_run(b, 1, &o, true, &r));
  CHECK(r.size == 1 && r.values[0] == 2 && r.pass_count == 0 && r.digit_reads == 0);
  datamunge_algorithms_RadixSortResult_free(&r);

  const datamunge_algorithms_RadixSortOptions cap = {2, 0};
  CHECK_STATUS(datamunge_algorithms_radix_sort_run(b, 3, &cap, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "radix_sort: input/work capacity");
  const datamunge_algorithms_RadixSortOptions hist = {0, 1000};
  CHECK_STATUS(datamunge_algorithms_radix_sort_run(b, 3, &hist, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "radix_sort: history policy");
  CHECK(r.values == NULL);
  return check_finish();
}
