/** @file cox_counting_test.c
 *  @brief C tests of the counting-process Cox model (stats/cox_counting.h). */
#include "../check.h"

#include <datamunge/stats/cox_counting.h>

int main(void) {
  datamunge_stats_CountingRecord rec[8];
  const double x[8] = {0.5, -1, 1.2, 0, -0.3, 2, 0.7, -0.8};
  const bool ev[8] = {true, true, false, true, true, false, true, true};
  const int clusters[8] = {0, 0, 1, 1, 2, 2, 3, 3};
  datamunge_stats_CoxCountingOptions o = datamunge_stats_CoxCountingOptions_init();
  datamunge_stats_CoxCountingFit fit;
  datamunge_stats_ProportionalHazardsTest zph;
  double mart[8], dev[8], s, sum = 0;
  size_t i;
  for (i = 0; i < 8; ++i) {
    rec[i].start = 0;
    rec[i].stop = (double)(i + 1);
    rec[i].event = ev[i];
  }

  /* Distinct event times: the null log likelihood is -sum log(risk set size). */
  o.ties = DATAMUNGE_STATS_COX_TIES_BRESLOW;
  CHECK_OK(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 8, 1), &o, &fit));
  CHECK_NEAR(fit.null_log_likelihood, -(log(8) + log(7) + log(5) + log(4) + log(2) + log(1)), 1e-12);
  CHECK(fit.p == 1 && fit.events == 6 && fit.converged);
  CHECK(fit.log_likelihood >= fit.null_log_likelihood);
  CHECK_NEAR(fit.reference[0], 0.2875, 1e-15);
  CHECK_NEAR(fit.standard_errors[0], sqrt(fit.covariance[0]), 0);
  CHECK(fit.n_baselines == 1 && fit.baselines[0].n_event_times == 6);
  CHECK(fit.baselines[0].cumulative_hazard[5] > fit.baselines[0].cumulative_hazard[0]);
  CHECK(fit.robust_covariance == NULL && fit.clusters == 0 && fit.robust_wald.p_value == 1);
  CHECK(fit.likelihood_ratio.p_value >= 0 && fit.likelihood_ratio.p_value <= 1);
  /* Survival is 1 before the first event and decreases afterwards. */
  CHECK_OK(datamunge_stats_CoxCountingFit_predict_survival(&fit, 0.5, x, 1, 0, &s));
  CHECK_NEAR(s, 1, 0);
  CHECK_OK(datamunge_stats_CoxCountingFit_predict_survival(&fit, 8, x, 1, 0, &s));
  CHECK(s > 0 && s < 1);
  CHECK_STATUS(datamunge_stats_CoxCountingFit_predict_survival(&fit, 1, x, 1, 3, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CoxCountingFit::predict_survival: unknown stratum");
  CHECK_STATUS(datamunge_stats_CoxCountingFit_predict_survival(&fit, -1, x, 1, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CoxCountingFit::predict_survival: invalid time or covariates");

  /* Breslow martingale residuals sum to zero at the estimate. */
  CHECK_OK(datamunge_stats_cox_residuals(rec, 8, datamunge_cmat_f64_of(x, 8, 1), &fit, &o, mart, dev));
  for (i = 0; i < 8; ++i) {
    sum += mart[i];
    CHECK(mart[i] <= 1);
    CHECK((mart[i] >= 0) == (dev[i] >= 0));
  }
  CHECK_NEAR(sum, 0, 1e-6);

  CHECK_OK(datamunge_stats_test_proportional_hazards(rec, 8, datamunge_cmat_f64_of(x, 8, 1), fit.coefficients, 1, &o,
                                                     DATAMUNGE_STATS_TIME_TRANSFORM_KM, &zph));
  CHECK(zph.p == 1 && zph.n_events == 6 && zph.global.degrees_of_freedom == 1);
  CHECK_NEAR(zph.terms[0].statistic, zph.global.statistic, 1e-12);
  CHECK(zph.event_records[0] == 0 && zph.event_times[5] == 8);
  datamunge_stats_ProportionalHazardsTest_clear(&zph);
  CHECK(zph.terms == NULL);
  datamunge_stats_CoxCountingFit_clear(&fit);
  CHECK(fit.coefficients == NULL && fit.baselines == NULL);

  /* Clusters give a robust covariance. */
  o = datamunge_stats_CoxCountingOptions_init();
  o.clusters = clusters;
  o.n_clusters = 8;
  CHECK_OK(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 8, 1), &o, &fit));
  CHECK(fit.clusters == 4 && fit.robust_covariance != NULL);
  CHECK_NEAR(fit.robust_standard_errors[0], sqrt(fit.robust_covariance[0]), 0);
  datamunge_stats_CoxCountingFit_clear(&fit);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 4, 2), NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_cox_counting: need one nonempty covariate row per record");
  o = datamunge_stats_CoxCountingOptions_init();
  o.ties = (datamunge_stats_CoxTies)7;
  CHECK_STATUS(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 8, 1), &o, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_cox_counting: unknown tie method");
  rec[3].stop = 0;
  CHECK_STATUS(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 8, 1), NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_cox_counting: intervals need finite start < stop");
  rec[3].stop = 4;
  for (i = 0; i < 8; ++i) rec[i].event = false;
  CHECK_STATUS(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(x, 8, 1), NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_cox_counting: no events");
  CHECK_STATUS(datamunge_stats_test_proportional_hazards(rec, 8, datamunge_cmat_f64_of(x, 8, 1), x, 2, NULL,
                                                         DATAMUNGE_STATS_TIME_TRANSFORM_KM, &zph),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "test_proportional_hazards: data do not match the fit");
  {
    /* A constant covariate makes the information singular. */
    const double c[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    for (i = 0; i < 8; ++i) rec[i].event = ev[i];
    CHECK_STATUS(datamunge_stats_fit_cox_counting(rec, 8, datamunge_cmat_f64_of(c, 8, 1), NULL, &fit),
                 DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "fit_cox_counting: information matrix is singular");
  }
  return check_finish();
}
