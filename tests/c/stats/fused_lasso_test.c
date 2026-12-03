/** @file fused_lasso_test.c
 *  @brief C tests of the fused lasso. */
#include "../check.h"

#include <datamunge/stats/fused_lasso.h>

#include <math.h>

int main(void) {
  double x[8 * 3], y[8], coef[3], pred[8];
  datamunge_stats_FusedLassoSegment seg[3];
  datamunge_stats_FusedLassoOptions o = datamunge_stats_FusedLassoOptions_default();
  datamunge_stats_FusedLassoFit fit;
  size_t i;
  for (i = 0; i < 8; ++i) {
    x[i * 3 + 0] = (double)(i % 2);
    x[i * 3 + 1] = (double)((i / 2) % 2);
    x[i * 3 + 2] = (double)((i / 4) % 2);
    y[i] = 1.0 + 3.0 * x[i * 3 + 0] + 1.0 * x[i * 3 + 1] - 2.0 * x[i * 3 + 2];
  }
  CHECK(o.max_iterations == 10000 && o.tolerance == 1e-8 && o.weights == NULL);
  CHECK_OK(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(x, 8, 3), y, 8, &o, &fit, coef, seg));
  CHECK(fit.converged);
  CHECK_NEAR(coef[0], 3.0, 1e-6);
  CHECK_NEAR(coef[1], 1.0, 1e-6);
  CHECK_NEAR(coef[2], -2.0, 1e-6);
  CHECK_NEAR(fit.intercept, 1.0, 1e-6);
  CHECK(fit.segment_count == 3 && seg[2].begin == 2 && seg[2].end == 3);
  CHECK_OK(datamunge_stats_fused_lasso_predict(datamunge_cmat_f64_of(x, 8, 3), coef, 3, fit.intercept, pred));
  CHECK_NEAR(pred[7], 3.0, 1e-5);

  o.lambda_difference = 1e3;
  CHECK_OK(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(x, 8, 3), y, 8, &o, &fit, coef, seg));
  CHECK(fit.segment_count == 1 && seg[0].begin == 0 && seg[0].end == 3);
  CHECK(coef[0] == coef[1] && coef[1] == coef[2]);
  CHECK(fit.kkt_residual >= 0);

  o.lambda_difference = 0;
  o.lambda_l1 = 1e3;
  CHECK_OK(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(x, 8, 3), y, 8, &o, &fit, coef, seg));
  CHECK(coef[0] == 0 && coef[1] == 0 && coef[2] == 0);
  CHECK_NEAR(fit.intercept, 1.0 + 1.5 + 0.5 - 1.0, 1e-12);

  o.lambda_l1 = -1;
  CHECK_STATUS(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(x, 8, 3), y, 8, &o, &fit, coef, seg),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fused lasso: invalid data or solver controls");
  CHECK_STATUS(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(x, 8, 3), y, 7, NULL, &fit, coef, seg),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
