/* C tests for stats/robust_tests.h. */
#include <datamunge/stats/robust_tests.h>

#include "../check.h"

int main(void) {
  const double x[6] = {1, 2, 3, 4, 5, 6};
  const double y[6] = {7, 8, 9, 10, 11, 12};
  const double z[6] = {1.5, 2.5, 3.5, 4.5, 5.5, 6.5};
  const double c[3] = {2, 2, 2};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_CliffsDeltaResult d;

  /* Complete separation: every x below every y. */
  CHECK_OK(datamunge_stats_cliffs_delta(x, 6, y, 6, 0.95, &d));
  CHECK_NEAR(d.estimate, -1.0, 0.0);
  CHECK_NEAR(d.standard_error, 0.0, 0.0);
  CHECK(!d.has_confidence_interval);
  CHECK_OK(datamunge_stats_cliffs_delta(x, 6, z, 6, 0.95, &d));
  /* 15 of 36 pairs have x > z: delta = (15 - 21) / 36. */
  CHECK_NEAR(d.estimate, -6.0 / 36.0, 1e-15);
  CHECK(d.has_confidence_interval && d.lower >= -1 && d.upper <= 1 && d.lower < d.estimate && d.estimate < d.upper);

  CHECK_OK(datamunge_stats_brunner_munzel_test(x, 6, z, 6, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.estimate1, 15.0 / 36.0, 1e-15);
  CHECK(r.p_value > 0 && r.p_value <= 1);
  CHECK_STR(r.method, "Brunner\xE2\x80\x93Munzel test with Student t reference");
  CHECK_STATUS(datamunge_stats_brunner_munzel_test(x, 6, y, 6, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "brunner_munzel_test: rank-placement variance is zero");

  CHECK_OK(datamunge_stats_yuen_test(x, 6, y, 6, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  /* No trimming: Welch t with equal variances 3.5, t = -6 / sqrt(3.5/6 * 2), df = 10. */
  CHECK_NEAR(r.statistic, -6.0 / sqrt(3.5 / 3.0), 1e-12);
  CHECK_NEAR(r.parameter1, 10.0, 1e-12);
  CHECK_NEAR(r.estimate1, 3.5, 0.0);
  CHECK_NEAR(r.estimate2, 9.5, 0.0);
  CHECK(r.has_conf_int && r.conf_int_lower < -6 && r.conf_int_upper > -6);
  CHECK_STR(r.method, "Yuen's unequal-variance trimmed-mean t test");
  CHECK_OK(datamunge_stats_yuen_test(x, 6, y, 6, 0.2, DATAMUNGE_STATS_ALTERNATIVE_LESS, 0.95, &r));
  CHECK(isinf(r.conf_int_lower) && r.conf_int_lower < 0);
  CHECK_STATUS(datamunge_stats_yuen_test(c, 3, c, 3, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "yuen_test: standard error must be positive and finite");
  CHECK_STATUS(datamunge_stats_yuen_test(x, 3, y, 6, 0.4, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "yuen_test: need at least two retained observations per group");
  CHECK_STATUS(datamunge_stats_yuen_test(x, 6, y, 6, 0.2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1.5, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_cliffs_delta(x, 1, y, 6, 0.95, &d), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
