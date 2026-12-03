/** @file normality_test_test.c
 *  @brief C tests of the Shapiro-Francia test. */
#include "../check.h"

#include <datamunge/stats/normality_test.h>

#include <math.h>

int main(void) {
  const double x[] = {-1.2, 0.3, 0.8, -0.4, 1.9, 0.1, -0.7, 0.5};
  const double skew[] = {1, 1, 1, 1, 1, 1, 1, 50};
  const double c[] = {2, 2, 2, 2, 2};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  double w1;
  CHECK_OK(datamunge_stats_shapiro_francia_test(x, 8, &r));
  CHECK(r.statistic > 0.9 && r.statistic <= 1.0);
  CHECK_NEAR(r.estimate1, r.statistic, 0);
  CHECK(r.p_value > 0.1 && r.p_value <= 1.0);
  CHECK_STR(r.method, "Shapiro-Francia normality test");
  w1 = r.statistic;
  CHECK_OK(datamunge_stats_shapiro_francia_test(skew, 8, &r));
  CHECK(r.statistic < w1);
  CHECK(r.p_value < 0.01);
  CHECK_STATUS(datamunge_stats_shapiro_francia_test(x, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  CHECK_STATUS(datamunge_stats_shapiro_francia_test(c, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shapiro_francia_test: sample is constant");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
