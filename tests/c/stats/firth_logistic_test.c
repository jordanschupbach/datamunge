/** @file firth_logistic_test.c
 *  @brief C tests for Firth logistic regression (firth_logistic.h). */
#include <datamunge/stats/firth_logistic.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Intercept only, k successes in n trials: the Firth estimate is logit((k + 1/2) / (n + 1)). */
  const double x[5] = {1, 1, 1, 1, 1};
  const double y[5] = {1, 1, 1, 0, 0};
  datamunge_stats_FirthLogisticOptions o = {NULL, 0, NULL, 0, 300, 1e-10, 1, 0.95};
  datamunge_stats_FirthLogisticResult r;
  CHECK_OK(datamunge_stats_firth_logistic(datamunge_cmat_f64_of(x, 5, 1), y, 5, &o, &r));
  CHECK_NEAR(r.coefficients[0], log(3.5 / 2.5), 1e-9);
  CHECK_NEAR(r.fitted[0], 3.5 / 6, 1e-9);
  /* Inverse information 1 / (n p (1 - p)). */
  CHECK_NEAR(r.covariance[0], 1 / (5 * (3.5 / 6) * (2.5 / 6)), 1e-8);
  CHECK(r.interval_count == 1 && r.intervals[0].lower.value < r.coefficients[0] && r.intervals[0].upper.value > r.coefficients[0]);
  double pred[1];
  const double one[1] = {1};
  CHECK_OK(datamunge_stats_firth_logistic_predict(r.coefficients, 1, datamunge_cmat_f64_of(one, 1, 1), pred));
  CHECK_NEAR(pred[0], 3.5 / 6, 1e-9);
  datamunge_stats_FirthLogisticResult_clear(&r);

  /* Complete separation still gives finite estimates. */
  const double xs[8] = {1, -2, 1, -1, 1, 1, 1, 2};
  const double ys[4] = {0, 0, 1, 1};
  o.profile_intervals = 0;
  CHECK_OK(datamunge_stats_firth_logistic(datamunge_cmat_f64_of(xs, 4, 2), ys, 4, &o, &r));
  CHECK(isfinite(r.coefficients[1]) && r.coefficients[1] > 0 && r.interval_count == 0);
  datamunge_stats_FirthLogisticResult_clear(&r);

  /* Errors. */
  const double half[5] = {0.5, 1, 1, 0, 0};
  CHECK_STATUS(datamunge_stats_firth_logistic(datamunge_cmat_f64_of(x, 5, 1), half, 5, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "firth_logistic: invalid counts or weights");
  CHECK_STATUS(datamunge_stats_firth_logistic(datamunge_cmat_f64_of(x, 5, 1), y, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "firth_logistic: invalid model shape or options");
  const double nan1[1] = {NAN};
  CHECK_STATUS(datamunge_stats_firth_logistic_predict(nan1, 1, datamunge_cmat_f64_of(one, 1, 1), pred), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
