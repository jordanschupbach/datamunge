/** @file survey_calibration_test.c
 *  @brief C tests for survey weight calibration and raking. */
#include <datamunge/stats/survey_calibration.h>

#include "../check.h"

int main(void) {
  /* Calibrate four unit weights to a population of 8 with x total 20. */
  const double w[] = {1, 1, 1, 1};
  const double x[] = {1, 1, 1, 2, 1, 3, 1, 4};
  const double t[] = {8, 20};
  datamunge_stats_CalibrationResult r;
  CHECK_OK(datamunge_stats_calibrate_weights(w, 4, datamunge_cmat_f64_of(x, 4, 2), t, 2, NULL, &r));
  CHECK(r.converged && r.n == 4 && r.constraints == 2);
  CHECK_NEAR(r.achieved[0], 8, 1e-8);
  CHECK_NEAR(r.achieved[1], 20, 1e-8);
  CHECK_NEAR(r.weights[0] + r.weights[1] + r.weights[2] + r.weights[3], 8, 1e-8);
  CHECK_NEAR(r.g[0], r.weights[0], 0);
  datamunge_stats_CalibrationResult_clear(&r);
  CHECK(r.weights == NULL);

  datamunge_stats_CalibrationOptions o = datamunge_stats_CalibrationOptions_default();
  o.distance = DATAMUNGE_STATS_CALIBRATION_RAKING;
  CHECK_OK(datamunge_stats_calibrate_weights(w, 4, datamunge_cmat_f64_of(x, 4, 2), t, 2, &o, &r));
  CHECK(r.converged); /* sample x mean already equals 20 / 8: every weight becomes 2 */
  CHECK_NEAR(r.weights[0], 2, 1e-8);
  CHECK_NEAR(r.weights[3], 2, 1e-8);
  datamunge_stats_CalibrationResult_clear(&r);
  o.distance = DATAMUNGE_STATS_CALIBRATION_LOGIT;
  CHECK_STATUS(datamunge_stats_calibrate_weights(w, 4, datamunge_cmat_f64_of(x, 4, 2), t, 2, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "calibrate_weights: logit calibration needs finite bounds");
  o.lower = 0.5;
  o.upper = 4;
  CHECK_OK(datamunge_stats_calibrate_weights(w, 4, datamunge_cmat_f64_of(x, 4, 2), t, 2, &o, &r));
  CHECK(r.converged && r.g[0] > 0.5 && r.g[3] < 4);
  datamunge_stats_CalibrationResult_clear(&r);
  const double dep[] = {1, 2, 1, 2, 1, 2, 1, 2};
  CHECK_STATUS(datamunge_stats_calibrate_weights(w, 4, datamunge_cmat_f64_of(dep, 4, 2), t, 2, NULL, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "calibrate_weights: singular constraint matrix (linearly dependent columns)");

  /* Raking a 2 x 2 table to margins (6, 2) and (3, 5). */
  const size_t rows[] = {0, 0, 1, 1}, cols[] = {0, 1, 0, 1};
  const double rt[] = {6, 2}, ct[] = {3, 5};
  const datamunge_stats_RakingMargin margins[] = {{rows, 4, rt, 2}, {cols, 4, ct, 2}};
  CHECK_OK(datamunge_stats_rake_weights(w, 4, margins, 2, NULL, &r));
  CHECK(r.converged && r.constraints == 4);
  CHECK_NEAR(r.weights[0] + r.weights[1], 6, 1e-9);
  CHECK_NEAR(r.weights[0] + r.weights[2], 3, 1e-9);
  CHECK_NEAR(r.achieved[3], 5, 1e-9);
  datamunge_stats_CalibrationResult_clear(&r);
  const double bad[] = {6, 3};
  const datamunge_stats_RakingMargin mismatch[] = {{rows, 4, rt, 2}, {cols, 4, bad, 2}};
  CHECK_STATUS(datamunge_stats_rake_weights(w, 4, mismatch, 2, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rake_weights: margins must have the same grand total");
  return check_finish();
}
