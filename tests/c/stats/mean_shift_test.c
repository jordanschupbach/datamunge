/* C tests for datamunge/stats/mean_shift.h. */
#include <datamunge/stats/mean_shift.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Two well separated pairs -> two modes near the pair centres. */
  const double x[8] = {0.0, 0.0, 0.2, 0.0, 10.0, 10.0, 10.2, 10.0};
  const datamunge_stats_MeanShiftOptions opt = {300, 1e-8, 1e-3};
  datamunge_stats_MeanShiftFit fit;
  CHECK_OK(datamunge_stats_fit_mean_shift(datamunge_cmat_f64_of(x, 4, 2), 1.0, &opt, &fit));
  CHECK(fit.mode_count == 2 && fit.dimension == 2 && fit.n == 4);
  CHECK(fit.labels[0] == fit.labels[1] && fit.labels[2] == fit.labels[3] && fit.labels[0] != fit.labels[2]);
  for (int i = 0; i < 4; ++i) CHECK(fit.converged[i] == 1);
  const size_t a = fit.labels[0], b = fit.labels[2];
  CHECK_NEAR(fit.modes[a * 2], 0.1, 1e-6);
  CHECK_NEAR(fit.modes[a * 2 + 1], 0.0, 1e-6);
  CHECK_NEAR(fit.modes[b * 2], 10.1, 1e-6);
  /* Equal clusters have (nearly) equal density. */
  CHECK_NEAR(fit.log_density[0], fit.log_density[1], 1e-9);
  datamunge_stats_MeanShiftFit_free(&fit);
  CHECK(fit.modes == NULL);

  /* One observation: its own mode, log density of a single Gaussian at its centre. */
  const double one[1] = {3.0};
  CHECK_OK(datamunge_stats_fit_mean_shift(datamunge_cmat_f64_of(one, 1, 1), 2.0, &opt, &fit));
  CHECK(fit.mode_count == 1 && fit.modes[0] == 3.0 && fit.iterations[0] == 0);
  CHECK_NEAR(fit.log_density[0], -log(2.0) - 0.5 * log(2 * 3.14159265358979323846), 1e-14);
  datamunge_stats_MeanShiftFit_free(&fit);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_fit_mean_shift(datamunge_cmat_f64_of(one, 1, 1), 0.0, &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mean shift: invalid observations, bandwidth or tolerances");
  const double bad[2] = {1.0, NAN};
  CHECK_STATUS(datamunge_stats_fit_mean_shift(datamunge_cmat_f64_of(bad, 2, 1), 1.0, &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
