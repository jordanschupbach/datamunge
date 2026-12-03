/* C tests for stats/detail/test_common (validation, moments and tails of the classical tests). */
#include <datamunge/stats/detail/test_common.h>

#include "../../check.h"

#include <math.h>

int main(void) {
  const double                x[4] = {1.0, 2.0, 3.0, 4.0}, bad[2] = {1.0, NAN};
  datamunge_stats_TestMoments m;
  double                      p = -1;

  CHECK_OK(datamunge_stats_detail_check_alternative(DATAMUNGE_STATS_ALTERNATIVE_GREATER));
  CHECK_STATUS(datamunge_stats_detail_check_alternative((datamunge_stats_Alternative)3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: invalid alternative");
  CHECK_OK(datamunge_stats_detail_check_confidence(0.95));
  CHECK_STATUS(datamunge_stats_detail_check_confidence(1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: require 0 < conf_level < 1");
  CHECK_STATUS(datamunge_stats_detail_check_sample(x, 1, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  CHECK_STATUS(datamunge_stats_detail_check_sample(bad, 2, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: observations must be finite");

  CHECK_OK(datamunge_stats_detail_test_moments(x, 4, &m));
  CHECK_NEAR((double)m.mean, 2.5, 1e-15);
  CHECK_NEAR((double)m.variance, 5.0 / 3.0, 1e-15);

  CHECK_OK(datamunge_stats_detail_normal_test_p(0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &p));
  CHECK(p == 1.0);
  CHECK_OK(datamunge_stats_detail_normal_test_p(1.959963984540054, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &p));
  CHECK_NEAR(p, 0.05, 1e-12);
  CHECK_OK(datamunge_stats_detail_normal_test_p(-1.6448536269514722, DATAMUNGE_STATS_ALTERNATIVE_LESS, &p));
  CHECK_NEAR(p, 0.05, 1e-12);
  CHECK_OK(datamunge_stats_detail_student_test_p(0.0, 5.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &p));
  CHECK(p == 1.0);
  /* t(1) is Cauchy: P(T > 1) = 1/4. */
  CHECK_OK(datamunge_stats_detail_student_test_p(1.0, 1.0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &p));
  CHECK_NEAR(p, 0.25, 1e-12);
  CHECK_STATUS(datamunge_stats_detail_student_test_p(1.0, -1.0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &p),
               DATAMUNGE_INVALID_ARGUMENT);

  /* F(2, 2): P(F >= x) = 1 / (1 + x). */
  CHECK_OK(datamunge_stats_detail_f_test_survival(3.0, 2.0, 2.0, &p));
  CHECK_NEAR(p, 0.25, 1e-12);
  CHECK_OK(datamunge_stats_detail_f_test_survival(INFINITY, 2.0, 2.0, &p));
  CHECK(p == 0.0);
  /* chi-square(2): P(X >= x) = exp(-x / 2). */
  CHECK_NEAR(datamunge_stats_detail_chi_squared_test_survival(3.0, 2.0), exp(-1.5), 1e-12);
  CHECK(datamunge_stats_detail_chi_squared_test_survival(0.0, 2.0) == 1.0);
  CHECK(datamunge_stats_detail_chi_squared_test_survival(INFINITY, 2.0) == 0.0);
  CHECK_NEAR((double)datamunge_stats_detail_test_log_choose(10, 3), log(120.0), 1e-12);

  /* Binomial(10, 1/2): P(X <= 2) = 56/1024; two-sided at 2 doubles it. */
  CHECK_OK(datamunge_stats_detail_binomial_test_p(2, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_LESS, &p));
  CHECK_NEAR(p, 56.0 / 1024.0, 1e-12);
  CHECK_OK(datamunge_stats_detail_binomial_test_p(8, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &p));
  CHECK_NEAR(p, 56.0 / 1024.0, 1e-12);
  CHECK_OK(datamunge_stats_detail_binomial_test_p(2, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &p));
  CHECK_NEAR(p, 112.0 / 1024.0, 1e-12);
  CHECK_OK(datamunge_stats_detail_binomial_test_p(0, 10, 0.0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &p));
  CHECK(p == 1.0);
  CHECK_OK(datamunge_stats_detail_binomial_test_p(3, 10, 1.0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &p));
  CHECK(p == 0.0);
  return check_finish();
}
