/** @file conditional_logistic_test.c
 *  @brief C tests of conditional logistic regression (datamunge/stats/conditional_logistic.h).
 */
#include <datamunge/stats/conditional_logistic.h>

#include "../check.h"

int main(void) {
  /* 1:1 matched pairs with a binary exposure: the conditional MLE is log(n10 / n01), the ratio
     of discordant pairs (here 6 case-exposed and 2 control-exposed pairs). */
  double x[40];
  double cases[40];
  int64_t strata[40];
  int r = 0;
  for (int pair = 0; pair < 20; ++pair) {
    double case_x = 0, control_x = 0;
    if (pair < 6) case_x = 1;            /* discordant, case exposed */
    else if (pair < 8) control_x = 1;    /* discordant, control exposed */
    else if (pair < 14) case_x = control_x = 1;
    x[r] = case_x, cases[r] = 1, strata[r] = pair, ++r;
    x[r] = control_x, cases[r] = 0, strata[r] = pair, ++r;
  }
  datamunge_stats_ConditionalLogisticResult res;
  CHECK_OK(datamunge_stats_conditional_logistic(datamunge_cmat_f64_of(x, 40, 1), cases, 40, strata, 40, NULL, &res));
  CHECK(res.status == DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_CONVERGED);
  CHECK_NEAR(res.coefficients[0], log(3.0), 1e-8);
  CHECK(res.covariance != NULL);
  CHECK_NEAR(res.covariance[0], 1.0 / 6 + 1.0 / 2, 1e-6); /* 1/n10 + 1/n01 */
  CHECK(res.informative_strata == 20);
  CHECK_NEAR(res.null_log_likelihood, -20 * log(2.0), 1e-12);
  CHECK_NEAR(res.fitted_probabilities[0], 0.75, 1e-8); /* exposed case in a discordant pair */
  CHECK_NEAR(res.fitted_probabilities[16] + res.fitted_probabilities[17], 1.0, 1e-12);
  datamunge_stats_ConditionalLogisticResult_clear(&res);
  CHECK(res.coefficients == NULL);

  /* Perfect separation. */
  for (int i = 0; i < 40; ++i) x[i] = cases[i] + 0.1 * (i % 3);
  CHECK_OK(datamunge_stats_conditional_logistic(datamunge_cmat_f64_of(x, 40, 1), cases, 40, strata, 40, NULL, &res));
  CHECK(res.status == DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_SEPARATED && res.covariance == NULL);
  datamunge_stats_ConditionalLogisticResult_clear(&res);

  cases[0] = 0.5;
  CHECK_STATUS(datamunge_stats_conditional_logistic(datamunge_cmat_f64_of(x, 40, 1), cases, 40, strata, 40, NULL, &res),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conditional_logistic: invalid design, cases, strata, or controls");
  cases[0] = 1;
  for (int i = 0; i < 40; ++i) x[i] = 2.0;
  CHECK_STATUS(datamunge_stats_conditional_logistic(datamunge_cmat_f64_of(x, 40, 1), cases, 40, strata, 40, NULL, &res),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conditional_logistic: no mixed strata or a constant within-stratum predictor");
  datamunge_stats_ConditionalLogisticResult_clear(NULL);
  return check_finish();
}
