/** @file variance_test_test.c
 *  @brief C tests of the variance-ratio F test. */
#include "../check.h"

#include <datamunge/stats/variance_test.h>

#include <math.h>

int main(void) {
  const double x[] = {1, 2, 3};
  const double y[] = {2, 4, 6};
  const double c[] = {5, 5, 5};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_f_test_variance(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK_NEAR(r.statistic, 0.25, 1e-15);
  CHECK_NEAR(r.estimate1, 0.25, 1e-15);
  CHECK_NEAR(r.parameter1, 2, 0);
  CHECK_NEAR(r.parameter2, 2, 0);
  CHECK_NEAR(r.p_value, 0.4, 1e-12); /* F(2,2) cdf is x / (1 + x) */
  CHECK(r.has_conf_int && r.conf_int_lower < 0.25 && r.conf_int_upper > 0.25);
  /* F(2,2) lower 2.5% quantile q solves q/(1+q) = 0.025 */
  CHECK_NEAR(r.conf_int_lower, 0.25 * (0.025 / 0.975), 1e-12);
  CHECK_STR(r.method, "F test to compare two variances");
  CHECK_OK(datamunge_stats_f_test_variance(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_LESS, 0.9, &r));
  CHECK_NEAR(r.p_value, 0.2, 1e-12);
  CHECK_NEAR(r.conf_int_lower, 0.0, 0);
  CHECK_OK(datamunge_stats_f_test_variance(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 0.9, &r));
  CHECK_NEAR(r.p_value, 0.8, 1e-12);
  CHECK(isinf(r.conf_int_upper));
  CHECK_STATUS(datamunge_stats_f_test_variance(x, 1, y, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "f_test_variance: each sample needs at least 2 observations");
  CHECK_STATUS(datamunge_stats_f_test_variance(x, 3, c, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "f_test_variance: positive finite variances required");
  CHECK_STATUS(datamunge_stats_f_test_variance(x, 3, y, 3, (datamunge_stats_Alternative)7, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: invalid alternative");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
