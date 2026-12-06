/* C tests for algorithms/package_merge.h. */
#include <datamunge/algorithms/package_merge.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PackageMergeOptions def = {1000000, 10000000, 1000000};
  uint64_t* w = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_package_merge_demo_weights(&w, &n));
  CHECK(n == 9 && w[0] == 20 && w[8] == 1);

  datamunge_algorithms_PackageMergeRun r;
  CHECK_OK(datamunge_algorithms_package_merge_run(w, n, 4, def, &r));
  CHECK(r.length_count == 9 && r.actual_max_length == 4 && r.kraft_equality && r.kraft_sum == 1.0L);
  CHECK(r.lengths[0] <= r.lengths[8] && r.effective_levels == 4 && r.requested_max_length == 4);
  {
    uint64_t cost = 0;
    for (size_t i = 0; i < n; ++i) cost += w[i] * (uint64_t)r.lengths[i];
    CHECK(r.weighted_cost.high == 0 && r.weighted_cost.low == cost);
  }
  datamunge_algorithms_PackageMergeRun_free(&r);
  /* equal weights, power-of-two count: all lengths log2(n) */
  const uint64_t eq[] = {5, 5, 5, 5};
  CHECK_OK(datamunge_algorithms_package_merge_run(eq, 4, 8, def, &r));
  CHECK(r.lengths[0] == 2 && r.lengths[3] == 2 && r.weighted_cost.low == 40 && r.work.levels == 3);
  datamunge_algorithms_PackageMergeRun_free(&r);
  const uint64_t one[] = {7};
  CHECK_OK(datamunge_algorithms_package_merge_run(one, 1, 1, def, &r));
  CHECK(r.lengths[0] == 1 && r.kraft_sum == 0.5L && !r.kraft_equality && r.work.levels == 1);
  datamunge_algorithms_PackageMergeRun_free(&r);

  datamunge_algorithms_PackageMergeTrace t;
  CHECK_OK(datamunge_algorithms_package_merge_trace(eq, 4, 2, def, &t));
  CHECK(t.weight_count == 4 && t.coin_count == 6 && t.level_count == 2 && t.selected_count == 6);
  CHECK(t.coins[4].package && t.coins[4].left == 0 && t.coins[4].right == 1 && t.coins[4].cost.low == 10);
  CHECK(t.levels[1].coin_count == 6 && t.levels[1].coins[4] == 4);
  datamunge_algorithms_PackageMergeTrace_free(&t);
  datamunge_algorithms_PackageMergeOptions small = def;
  small.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_package_merge_trace(eq, 4, 2, small, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "package merge: actual trace quota");
  small = def;
  small.max_member_copies = 3;
  CHECK_STATUS(datamunge_algorithms_package_merge_run(eq, 4, 2, small, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "package merge: actual membership-copy quota");
  CHECK_STATUS(datamunge_algorithms_package_merge_run(eq, 4, 1, def, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "package merge: infeasible symbol/length capacity");
  CHECK_STATUS(datamunge_algorithms_package_merge_run(eq, 4, 0, def, &r), DATAMUNGE_INVALID_ARGUMENT);
  const uint64_t zero[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_package_merge_run(zero, 2, 3, def, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "package merge: complete positive weights required");
  const uint64_t huge[] = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
  CHECK_OK(datamunge_algorithms_package_merge_run(huge, 3, 2, def, &r));
  CHECK(r.weighted_cost.high == 4 && r.weighted_cost.low == UINT64_MAX - 4);
  datamunge_algorithms_PackageMergeRun_free(&r);

  char text[DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_COST_TEXT_SIZE];
  const datamunge_algorithms_PackageMergeCost big = {1, 0};
  CHECK(datamunge_algorithms_package_merge_cost_decimal(big, text) == 20);
  CHECK_STR(text, "18446744073709551616");
  CHECK(datamunge_algorithms_package_merge_cost_approximation(big) == 18446744073709551616.0);
  const datamunge_algorithms_PackageMergeCost midpoint = {1, 2048};
  const datamunge_algorithms_PackageMergeCost above_midpoint = {1, 2049};
  CHECK(datamunge_algorithms_package_merge_cost_approximation(midpoint) == 0x1p64);
  CHECK(datamunge_algorithms_package_merge_cost_approximation(above_midpoint) == 0x1.0000000000001p64);
  const datamunge_algorithms_PackageMergeCost wide_midpoint = {
      (UINT64_C(1) << 63) + (UINT64_C(1) << 10), 0};
  const datamunge_algorithms_PackageMergeCost wide_above = {wide_midpoint.high, 1};
  CHECK(datamunge_algorithms_package_merge_cost_approximation(wide_midpoint) == 0x1p127);
  CHECK(datamunge_algorithms_package_merge_cost_approximation(wide_above) == 0x1.0000000000001p127);
  datamunge_free(w);
  datamunge_algorithms_PackageMergeTrace_free(NULL);
  return check_finish();
}
