/* C tests for stats/fine_gray.h. */
#include <datamunge/stats/fine_gray.h>

#include "../check.h"

int main(void) {
  const datamunge_stats_CompetingRiskObservation obs[10] = {{1, 1}, {2, 2}, {3, 1}, {4, 0}, {5, 1},
                                                            {6, 2}, {7, 1}, {8, 0}, {9, 1}, {10, 2}};
  const datamunge_stats_CompetingRiskObservation none[3] = {{1, 2}, {2, 0}, {3, 2}};
  double x[10] = {0.5, -1.0, 0.2, 1.1, -0.3, 0.8, -0.7, 0.1, 0.9, -0.4};
  datamunge_stats_FineGrayOptions opt = datamunge_stats_FineGrayOptions_default();
  datamunge_stats_FineGrayFit fit = {0};
  double v, cov[1] = {0.0}, two[2] = {0, 0};
  size_t k;

  CHECK(opt.cause == 1 && opt.confidence == 0.95 && opt.max_iterations == 50 && opt.tolerance == 1e-10);
  CHECK_OK(datamunge_stats_fit_fine_gray(obs, 10, datamunge_cmat_f64_of(x, 10, 1), &opt, &fit));
  CHECK(fit.p == 1 && fit.converged);
  CHECK(fit.n_events == 5);
  CHECK(fit.event_times[0] == 1 && fit.event_times[4] == 9);
  for (k = 1; k < fit.n_events; ++k) CHECK(fit.baseline_cumulative_hazard[k] > fit.baseline_cumulative_hazard[k - 1]);
  CHECK(fit.standard_errors[0] > 0 && fit.p_values[0] > 0 && fit.p_values[0] <= 1);
  CHECK_NEAR(fit.hazard_ratios[0], exp(fit.coefficients[0]), 1e-15);
  CHECK(fit.hazard_ratio_lower[0] < fit.hazard_ratios[0] && fit.hazard_ratios[0] < fit.hazard_ratio_upper[0]);
  CHECK(fit.log_likelihood >= fit.null_log_likelihood);
  CHECK_OK(datamunge_stats_FineGrayFit_predict_incidence(&fit, 0.5, cov, 1, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_stats_FineGrayFit_predict_incidence(&fit, 100, cov, 1, &v));
  CHECK_NEAR(v, 1 - exp(-fit.baseline_cumulative_hazard[4]), 1e-15);
  CHECK_STATUS(datamunge_stats_FineGrayFit_predict_incidence(&fit, 1, two, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FineGrayFit::predict_incidence: wrong covariate length");
  datamunge_stats_FineGrayFit_clear(&fit);

  CHECK_STATUS(datamunge_stats_fit_fine_gray(none, 3, datamunge_cmat_f64_of(x, 3, 1), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_fine_gray: no failures from the cause");
  CHECK_STATUS(datamunge_stats_fit_fine_gray(obs, 10, datamunge_cmat_f64_of(x, 9, 1), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  opt.cause = 0;
  CHECK_STATUS(datamunge_stats_fit_fine_gray(obs, 10, datamunge_cmat_f64_of(x, 10, 1), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_fine_gray: invalid confidence or cause");
  datamunge_stats_FineGrayFit_clear(NULL);
  return check_finish();
}
