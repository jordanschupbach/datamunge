/** @file aft_test.c
 *  @brief C tests for accelerated failure time models (aft.h). */
#include <datamunge/stats/aft.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Exponential model without covariates and no censoring: the MLE rate is n / sum(t). */
  const datamunge_stats_CensoredTime t[5] = {{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}};
  const datamunge_stats_AftOptions expo = {DATAMUNGE_STATS_AFT_EXPONENTIAL, 0.95, 100, 1e-12};
  datamunge_stats_AftFit fit;
  CHECK_OK(datamunge_stats_fit_aft(t, 5, datamunge_cmat_f64_of(NULL, 5, 0), &expo, &fit));
  CHECK(fit.coefficient_count == 1 && fit.covariance_size == 1 && fit.converged);
  CHECK_NEAR(fit.coefficients[0], log(3.0), 1e-8);
  CHECK_NEAR(fit.standard_errors[0], 1 / sqrt(5.0), 1e-6);
  CHECK(fit.scale == 1 && fit.null_log_likelihood == fit.log_likelihood && fit.p_value == 1);
  double s = 0;
  CHECK_OK(datamunge_stats_aft_predict_survival(fit.distribution, fit.coefficients, 1, fit.scale, 3, NULL, 0, &s));
  CHECK_NEAR(s, exp(-1.0), 1e-8);
  double median = 0;
  CHECK_OK(datamunge_stats_aft_predict_quantile(fit.distribution, fit.coefficients, 1, fit.scale, NULL, 0, 0.5, &median));
  CHECK_NEAR(median, 3 * log(2.0), 1e-7);
  CHECK_STATUS(datamunge_stats_aft_predict_quantile(fit.distribution, fit.coefficients, 1, fit.scale, NULL, 0, 1, &median),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_AftFit_clear(&fit);

  /* Weibull with a covariate and mixed censoring. */
  const datamunge_stats_CensoredTime mixed[8] = {{1, 1}, {2, INFINITY}, {0, 3}, {1, 2}, {4, 4}, {2.5, 2.5}, {3, 6}, {5, INFINITY}};
  const double x[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  const datamunge_stats_AftOptions weib = {DATAMUNGE_STATS_AFT_WEIBULL, 0.95, 100, 1e-10};
  CHECK_OK(datamunge_stats_fit_aft(mixed, 8, datamunge_cmat_f64_of(x, 8, 1), &weib, &fit));
  CHECK(fit.covariance_size == 3 && fit.degrees_of_freedom == 1 && fit.scale > 0);
  CHECK_NEAR(fit.time_ratios[0], exp(fit.coefficients[1]), 0);
  CHECK(fit.time_ratio_lower[0] < fit.time_ratios[0] && fit.time_ratios[0] < fit.time_ratio_upper[0]);
  CHECK(fit.log_likelihood >= fit.null_log_likelihood && fit.p_value > 0 && fit.p_value <= 1);
  datamunge_stats_AftFit_clear(&fit);

  /* Errors. */
  const datamunge_stats_CensoredTime right[2] = {{1, INFINITY}, {2, INFINITY}};
  CHECK_STATUS(datamunge_stats_fit_aft(right, 2, datamunge_cmat_f64_of(NULL, 2, 0), &weib, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_aft: every observation is right-censored");
  const double ones[5] = {1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_fit_aft(t, 5, datamunge_cmat_f64_of(ones, 5, 1), &weib, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_aft: covariates are collinear");
  return check_finish();
}
