/** @file t_test_test.c
 *  @brief C tests of the Student t tests. */
#include "../check.h"

#include <datamunge/stats/t_test.h>

#include <math.h>

int main(void) {
  const double x[] = {1, 2, 3, 4};
  const double y[] = {2, 4, 6, 9};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();

  CHECK_OK(datamunge_stats_t_test_one_sample(x, 4, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK_NEAR(r.statistic, 2.5 / sqrt((5.0 / 3.0) / 4.0), 1e-12);
  CHECK_NEAR(r.parameter1, 3.0, 0);
  CHECK_NEAR(r.estimate1, 2.5, 1e-15);
  CHECK(r.p_value > 0.03 && r.p_value < 0.031);
  CHECK(r.has_conf_int && r.conf_int_lower < 2.5 && r.conf_int_upper > 2.5);
  CHECK_NEAR(r.conf_int_lower + r.conf_int_upper, 5.0, 1e-12);
  CHECK_STR(r.method, "One Sample t-test");

  CHECK_OK(datamunge_stats_t_test_one_sample(x, 4, 0.0, DATAMUNGE_STATS_ALTERNATIVE_LESS, 0.95, &r));
  CHECK(isinf(r.conf_int_lower) && r.conf_int_lower < 0);
  CHECK(r.p_value > 0.98);

  CHECK_OK(datamunge_stats_t_test_two_sample(x, 4, y, 4, 1, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK_NEAR(r.parameter1, 6.0, 0);
  CHECK_NEAR(r.estimate2, 5.25, 1e-15);
  CHECK_STR(r.method, "Two Sample t-test");
  CHECK_OK(datamunge_stats_t_test_two_sample(x, 4, y, 4, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 0.9, &r));
  CHECK_STR(r.method, "Welch Two Sample t-test");
  CHECK(r.parameter1 > 3.0 && r.parameter1 < 6.0);
  CHECK(isinf(r.conf_int_upper));
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);

  CHECK_OK(datamunge_stats_t_test_paired(y, x, 4, 4, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK_STR(r.method, "Paired t-test");
  CHECK_NEAR(r.estimate1, 2.75, 1e-15);

  CHECK_STATUS(datamunge_stats_t_test_paired(x, y, 4, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t_test_paired: x and y must have the same length");
  CHECK_STATUS(datamunge_stats_t_test_one_sample(x, 1, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t_test: need at least 2 observations");
  CHECK_STATUS(datamunge_stats_t_test_one_sample(x, 4, NAN, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t_test: mu must be finite");
  {
    const double c[] = {3, 3, 3};
    CHECK_STATUS(datamunge_stats_t_test_one_sample(c, 3, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "t_test: standard error must be positive and finite");
  }
  CHECK_STATUS(datamunge_stats_t_test_one_sample(x, 4, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1.0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(r.method, "Paired t-test"); /* failure leaves the result untouched */
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
