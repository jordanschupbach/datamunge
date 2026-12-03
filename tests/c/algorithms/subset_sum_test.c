/* C tests for datamunge/algorithms/subset_sum.h */
#include <datamunge/algorithms/subset_sum.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  const long long v[6] = {3, 34, 4, 12, 5, 2};
  datamunge_algorithms_SubsetSumRun r;
  CHECK_OK(datamunge_algorithms_subset_sum_run(v, 6, 9, NULL, &r));
  CHECK(r.found && r.left_size == 3 && r.right_subsets == 8);
  {
    long long s = 0;
    size_t i;
    for (i = 0; i < r.index_count; ++i) s += v[r.indices[i]];
    CHECK(s == 9);
  }
  CHECK(r.right == NULL && r.probes == NULL && r.sort_comparisons > 0);
  datamunge_algorithms_SubsetSumRun_free(&r);

  CHECK_OK(datamunge_algorithms_subset_sum_trace(v, 6, 100, NULL, &r));
  CHECK(!r.found && r.index_count == 0 && r.left_probes == 8 && r.probe_count == 8 && r.right_count == 8);
  CHECK(r.right[3].mask == 3);
  CHECK_STR(r.right[3].sum, "17"); /* right half {12, 5, 2}: 12 + 5 */
  CHECK_STR(r.probes[1].needed, "97");
  datamunge_algorithms_SubsetSumRun_free(&r);
  datamunge_algorithms_SubsetSumRun_free(NULL);

  /* Sums beyond 64 bits are exact. */
  const long long w[4] = {LLONG_MAX, LLONG_MAX, -LLONG_MAX, LLONG_MIN};
  CHECK_OK(datamunge_algorithms_subset_sum_trace(w, 4, LLONG_MAX, NULL, &r));
  CHECK(r.found);
  CHECK_STR(r.right[3].sum, "-18446744073709551615"); /* -LLONG_MAX + LLONG_MIN */
  CHECK(r.probe_count == 2 && !r.probes[0].matched && r.probes[1].matched);
  CHECK_STR(r.probes[0].needed, "9223372036854775807");
  CHECK_STR(r.probes[1].left_sum, "9223372036854775807");
  CHECK_STR(r.probes[1].needed, "0");
  datamunge_algorithms_SubsetSumRun_free(&r);
  CHECK_OK(datamunge_algorithms_subset_sum_trace(w, 4, LLONG_MIN, NULL, &r));
  CHECK_STR(r.probes[0].needed, "-9223372036854775808");
  datamunge_algorithms_SubsetSumRun_free(&r);

  CHECK_OK(datamunge_algorithms_subset_sum_run(NULL, 0, 0, NULL, &r));
  CHECK(r.found && r.index_count == 0);
  datamunge_algorithms_SubsetSumRun_free(&r);
  CHECK_OK(datamunge_algorithms_subset_sum_run(NULL, 0, 1, NULL, &r));
  CHECK(!r.found);

  long long big[63] = {0};
  CHECK_STATUS(datamunge_algorithms_subset_sum_run(big, 63, 0, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "subset intrinsic62 keys");
  datamunge_algorithms_SubsetSumOptions o = datamunge_algorithms_SubsetSumOptions_default();
  o.max_half_subsets = 4;
  CHECK_STATUS(datamunge_algorithms_subset_sum_run(v, 6, 9, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "subset complete half geometry");
  o = datamunge_algorithms_SubsetSumOptions_default();
  o.max_records = 3;
  CHECK_STATUS(datamunge_algorithms_subset_sum_trace(v, 6, 9, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "subset history");
  return check_finish();
}
