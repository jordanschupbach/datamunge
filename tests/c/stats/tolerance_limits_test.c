/** @file tolerance_limits_test.c
 *  @brief C tests for tolerance limits. */
#include <datamunge/stats/tolerance_limits.h>

#include "../check.h"

int main(void) {
  double k = 0;
  /* Tabulated two-sided factors (Krishnamoorthy and Mathew): n = 10, P = 0.9, 1 - alpha = 0.95: 2.856 (Howe: 2.839). */
  CHECK_OK(datamunge_stats_normal_tolerance_factor(10, 0.9, 0.95, DATAMUNGE_STATS_TOLERANCE_TWO_SIDED,
                                                   DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT, &k));
  CHECK_NEAR(k, 2.856, 1e-3);
  CHECK_OK(datamunge_stats_normal_tolerance_factor(10, 0.9, 0.95, DATAMUNGE_STATS_TOLERANCE_TWO_SIDED,
                                                   DATAMUNGE_STATS_NORMAL_TOLERANCE_HOWE, &k));
  CHECK_NEAR(k, 2.839, 1e-3);
  /* One-sided n = 10, P = 0.9, 0.95: 2.355. */
  CHECK_OK(datamunge_stats_normal_tolerance_factor(10, 0.9, 0.95, DATAMUNGE_STATS_TOLERANCE_UPPER,
                                                   DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT, &k));
  CHECK_NEAR(k, 2.355, 1e-3);
  CHECK_STATUS(datamunge_stats_normal_tolerance_factor(10, 1, 0.95, DATAMUNGE_STATS_TOLERANCE_UPPER,
                                                       DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tolerance: coverage must be in (0, 1)");

  const double x[] = {1, 2, 3, 4, 5};
  datamunge_stats_ToleranceInterval t;
  CHECK_OK(datamunge_stats_normal_tolerance_interval(x, 5, 0.9, 0.95, DATAMUNGE_STATS_TOLERANCE_LOWER,
                                                     DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT, &t));
  CHECK(t.upper == INFINITY && t.lower < 3 && t.factor > 0 && t.feasible && t.achieved_confidence == 0.95);
  CHECK_NEAR(t.lower, 3 - t.factor * sqrt(2.5), 1e-12);

  /* Distribution-free: 59 observations give a 95 % / 95 % one-sided bound at the maximum. */
  double y[59];
  for (int i = 0; i < 59; ++i) y[i] = 58 - i;
  CHECK_OK(datamunge_stats_nonparametric_tolerance_interval(y, 59, 0.95, 0.95, DATAMUNGE_STATS_TOLERANCE_UPPER, &t));
  CHECK(t.feasible && t.upper_rank == 59 && t.upper == 58 && t.lower == -INFINITY);
  CHECK_NEAR(t.achieved_confidence, 1 - pow(0.95, 59), 1e-12);
  CHECK_OK(datamunge_stats_nonparametric_tolerance_interval(y, 59, 0.95, 0.95, DATAMUNGE_STATS_TOLERANCE_TWO_SIDED, &t));
  CHECK(!t.feasible && t.lower == -INFINITY && t.upper == INFINITY);
  CHECK_OK(datamunge_stats_nonparametric_tolerance_interval(y, 59, 0.5, 0.9, DATAMUNGE_STATS_TOLERANCE_TWO_SIDED, &t));
  CHECK(t.feasible && t.lower == t.lower_rank - 1 && t.upper == t.upper_rank - 1 && t.lower_rank + t.upper_rank == 60);
  CHECK_STATUS(datamunge_stats_nonparametric_tolerance_interval(y, 0, 0.5, 0.9, DATAMUNGE_STATS_TOLERANCE_LOWER, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
