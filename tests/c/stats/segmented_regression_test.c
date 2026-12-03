/** @file segmented_regression_test.c
 *  @brief C tests for continuous segmented regression. */
#include <datamunge/stats/segmented_regression.h>

#include "../check.h"

int main(void) {
  /* Broken stick: slope 1 up to x = 5, then slope -1, small alternating noise. */
  double x[21], y[21];
  for (int i = 0; i < 21; ++i) {
    x[i] = i * 0.5;
    y[i] = (x[i] < 5 ? x[i] : 10 - x[i]) + (i % 2 ? 0.01 : -0.01);
  }
  datamunge_stats_SegmentedRegressionResult r;
  CHECK_OK(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(x, 21), datamunge_cvec_f64_of(y, 21), NULL, &r));
  CHECK(r.breakpoint_count == 1 && r.n == 21 && r.converged);
  CHECK_NEAR(r.origin, 0, 0);
  CHECK_NEAR(r.breakpoints[0], 5, 0.02);
  CHECK_NEAR(r.slopes[0], 1, 0.01);
  CHECK_NEAR(r.slopes[1], -1, 0.01);
  CHECK_NEAR(r.fitted[10], 5, 0.05);
  CHECK(r.residual_sum_squares > 0 && r.residual_sum_squares < 0.01);
  CHECK(r.interval_count == 1);
  CHECK(r.intervals[0].lower.value < r.breakpoints[0] && r.breakpoints[0] < r.intervals[0].upper.value);
  CHECK_NEAR(r.intervals[0].likelihood_ratio_cutoff, 3.841458820694124, 1e-9);
  datamunge_stats_SegmentedRegressionResult_clear(&r);
  CHECK(r.breakpoints == NULL);

  datamunge_stats_SegmentedRegressionOptions o = datamunge_stats_SegmentedRegressionOptions_default();
  o.profile_intervals = 0;
  o.breakpoints = 2;
  CHECK_OK(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(x, 21), datamunge_cvec_f64_of(y, 21), &o, &r));
  CHECK(r.breakpoint_count == 2 && r.interval_count == 0 && r.breakpoints[0] <= r.breakpoints[1]);
  datamunge_stats_SegmentedRegressionResult_clear(&r);

  /* Exact fit: profiling needs residual dispersion. */
  for (int i = 0; i < 21; ++i) y[i] = x[i] < 5 ? x[i] : 10 - x[i];
  CHECK_STATUS(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(x, 21), datamunge_cvec_f64_of(y, 21), NULL, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "segmented_regression: positive residual dispersion is needed for profiling");
  CHECK_STATUS(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(x, 4), datamunge_cvec_f64_of(y, 4), NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "segmented_regression: incompatible data or search controls");
  for (int i = 0; i < 21; ++i) x[i] = 2;
  CHECK_STATUS(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(x, 21), datamunge_cvec_f64_of(y, 21), NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "segmented_regression: predictor range must be finite and positive");
  return check_finish();
}
