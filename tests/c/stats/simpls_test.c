/** @file simpls_test.c
 *  @brief C tests for SIMPLS partial least squares. */
#include <datamunge/stats/simpls.h>

#include "../check.h"

int main(void) {
  /* y = 2 x1 - x2 exactly: two components reproduce the least-squares fit. */
  const double x[] = {1, 0, 0, 1, 1, 1, 2, 1, 1, 3, 3, 2};
  double y[6];
  for (int i = 0; i < 6; ++i) y[i] = 2 * x[2 * i] - x[2 * i + 1];
  datamunge_stats_SIMPLSFit fit;
  CHECK_OK(datamunge_stats_fit_simpls(datamunge_cmat_f64_of(x, 6, 2), datamunge_cmat_f64_of(y, 6, 1), 5, NULL, &fit));
  CHECK(fit.score_weights.cols == 2 && fit.predictor_count == 2 && fit.response_count == 1);
  CHECK(fit.scores.rows == 6);
  double b[2];
  CHECK_OK(datamunge_stats_SIMPLSFit_coefficients(&fit, NULL, datamunge_mat_f64_of(b, 2, 1)));
  CHECK_NEAR(b[0], 2, 1e-12);
  CHECK_NEAR(b[1], -1, 1e-12);
  const double z[] = {10, 4};
  double pred = 0;
  CHECK_OK(datamunge_stats_SIMPLSFit_predict(&fit, datamunge_cmat_f64_of(z, 1, 2), NULL, datamunge_mat_f64_of(&pred, 1, 1)));
  CHECK_NEAR(pred, 16, 1e-11);
  const size_t zero = 0, three = 3;
  CHECK_OK(datamunge_stats_SIMPLSFit_predict(&fit, datamunge_cmat_f64_of(z, 1, 2), &zero, datamunge_mat_f64_of(&pred, 1, 1)));
  CHECK_NEAR(pred, fit.response_means[0], 0);
  CHECK_STATUS(datamunge_stats_SIMPLSFit_coefficients(&fit, &three, datamunge_mat_f64_of(b, 2, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIMPLS: invalid component count or fitted model");
  CHECK_STATUS(datamunge_stats_SIMPLSFit_predict(&fit, datamunge_cmat_f64_of(z, 2, 1), NULL, datamunge_mat_f64_of(b, 2, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIMPLS: incompatible predictors");
  datamunge_stats_SIMPLSFit_clear(&fit);
  CHECK(fit.predictor_means == NULL);

  /* One component maximizes covariance; scores have unit norm. */
  CHECK_OK(datamunge_stats_fit_simpls(datamunge_cmat_f64_of(x, 6, 2), datamunge_cmat_f64_of(y, 6, 1), 1, NULL, &fit));
  double ss = 0;
  for (int i = 0; i < 6; ++i) ss += fit.scores.data[i] * fit.scores.data[i];
  CHECK_NEAR(ss, 1, 1e-14);
  datamunge_stats_SIMPLSFit_clear(&fit);

  const int64_t fold[] = {1, 2, 3, 1, 2, 3};
  datamunge_stats_SIMPLSCrossValidation cv;
  CHECK_OK(datamunge_stats_cross_validate_simpls(datamunge_cmat_f64_of(x, 6, 2), datamunge_cmat_f64_of(y, 6, 1), fold, 6,
                                                 2, NULL, &cv));
  CHECK(cv.mse_size >= 2 && cv.selected_components < cv.mse_size);
  CHECK(cv.fit.score_weights.cols == cv.selected_components);
  CHECK(cv.mean_squared_error[cv.selected_components] <= cv.mean_squared_error[0]);
  datamunge_stats_SIMPLSCrossValidation_clear(&cv);
  const int64_t one[] = {1, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_cross_validate_simpls(datamunge_cmat_f64_of(x, 6, 2), datamunge_cmat_f64_of(y, 6, 1), one,
                                                     6, 2, NULL, &cv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIMPLS: each of at least two folds must leave two training rows");
  CHECK_STATUS(datamunge_stats_fit_simpls(datamunge_cmat_f64_of(x, 1, 2), datamunge_cmat_f64_of(y, 1, 1), 1, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
