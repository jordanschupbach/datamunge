/** @file nesting_test.c
 *  @brief C tests for first-fit decreasing nesting. */
#include <datamunge/algorithms/nesting.h>

#include "../check.h"

int main(void) {
  const double s[6] = {0.5, 0.7, 0.5, 0.2, 0.4, 0.2};
  datamunge_algorithms_NestingAnalysis a;
  CHECK_OK(datamunge_algorithms_nesting_analyze(s, 6, 1.0, &a));
  CHECK(a.bins == 3 && a.volume_lower_bound == 3);
  CHECK(a.order[0] == 1 && a.order[1] == 0 && a.order[2] == 2 && a.order[3] == 4 && a.order[4] == 3 && a.order[5] == 5);
  CHECK(a.loads[0] == 0.9 + 0.0 || a.loads[0] > 0.89); /* 0.7 + 0.2 */
  CHECK(a.loads[1] == 1.0); /* 0.5 + 0.5 exactly */
  datamunge_algorithms_NestingAnalysis_free(&a);
  CHECK(a.order == NULL);

  /* exact ceiling of the total volume */
  const double t3[3] = {0.5, 0.5, 0.25};
  int lb;
  CHECK_OK(datamunge_algorithms_nesting_lower_bound(t3, 3, 1.0, &lb));
  CHECK(lb == 2);
  CHECK_OK(datamunge_algorithms_nesting_lower_bound(t3, 2, 1.0, &lb));
  CHECK(lb == 1);
  CHECK_OK(datamunge_algorithms_nesting_lower_bound(t3, 0, 1.0, &lb));
  CHECK(lb == 0);

  datamunge_algorithms_NestingTrace t;
  CHECK_OK(datamunge_algorithms_nesting_trace(s, 6, 1.0, 0, &t));
  CHECK(t.captured_entries == 1 + 24 + t.analysis.bin_trials + 3);
  CHECK(t.placements[0].opened && t.placements[0].trial_count == 0);
  CHECK(t.trials[0].item == 0 && t.trials[0].comparison == 1 && !t.trials[0].fits);
  datamunge_algorithms_NestingTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_nesting_trace(s, 6, 1.0, 24, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nesting: capture quota exceeded");

  const int b0[2] = {0, 2}, b1[3] = {1, 3, 5}, b2[1] = {4};
  datamunge_algorithms_NestingBin bins[3] = {{b0, 2}, {b1, 3}, {b2, 1}};
  bool ok;
  CHECK_OK(datamunge_algorithms_nesting_feasible(s, 6, 1.0, bins, 3, &ok));
  CHECK(!ok); /* 0.7 + 0.2 + 0.2 > 1 */
  const int c1[2] = {1, 3}, c2[2] = {4, 5};
  datamunge_algorithms_NestingBin good[3] = {{b0, 2}, {c1, 2}, {c2, 2}};
  CHECK_OK(datamunge_algorithms_nesting_feasible(s, 6, 1.0, good, 3, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_nesting_feasible(s, 6, 1.0, good, 2, &ok));
  CHECK(!ok);

  CHECK_STATUS(datamunge_algorithms_nesting_analyze(s, 6, 0.0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nesting: finite positive capacity required");
  CHECK_STATUS(datamunge_algorithms_nesting_analyze(s, 6, 0.6, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nesting: items must lie in[0,capacity]");
  double d[30];
  datamunge_algorithms_nesting_demo_sizes(d);
  int in_range = 1;
  for (int i = 0; i < 30; ++i) in_range &= d[i] >= .15 && d[i] < .85;
  CHECK(in_range);
  return check_finish();
}
