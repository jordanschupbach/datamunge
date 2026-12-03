/** @file pspline_test.c
 *  @brief C tests for P-spline penalties, fits and diagnostics (pspline.h). */
#include <datamunge/fda/pspline.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>

int main(void) {
  double d[2 * 4];
  CHECK_OK(datamunge_fda_pspline_difference_matrix(4, 2, d));
  CHECK(d[0] == 1 && d[1] == -2 && d[2] == 1 && d[3] == 0 && d[5] == 1 && d[6] == -2 && d[7] == 1);
  double p[16];
  CHECK_OK(datamunge_fda_pspline_penalty_matrix(4, 2, p));
  CHECK(p[0] == 1 && p[5] == 5 && p[1] == -2 && p[6] == -4);
  CHECK_STATUS(datamunge_fda_pspline_penalty_matrix(2, 2, p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pspline_penalty_matrix: coefficient count must exceed penalty order");

  /* Linear B-splines on uniform knots: a straight line is in the null space of the second-order
   * penalty and is reproduced exactly. */
  double x[9], y[9];
  for (int i = 0; i < 9; ++i) {
    x[i] = i / 8.0;
    y[i] = 2 + 3 * x[i];
  }
  double* knots = NULL;
  size_t knot_count = 0;
  CHECK_OK(datamunge_fda_pspline_uniform_knots(x, 9, 1, 6, &knots, &knot_count));
  CHECK(knot_count == 8);
  const datamunge_fda_BSplineBasisView basis = {1, knots, knot_count, 6};
  datamunge_fda_PSplineFit fit;
  CHECK_OK(datamunge_fda_fit_pspline(x, 9, y, 9, &basis, 10.0, 2, &fit));
  CHECK(fit.basis_size == 6 && fit.observations == 9);
  for (int i = 0; i < 9; ++i) CHECK_NEAR(fit.fitted[i], y[i], 1e-10);
  CHECK_NEAR(fit.r_squared, 1.0, 1e-12);
  CHECK(fit.effective_degrees_of_freedom > 1.9 && fit.effective_degrees_of_freedom < 6.0);
  double pred[1];
  const double at[1] = {0.5};
  CHECK_OK(datamunge_fda_pspline_predict(&basis, fit.coefficients, 6, at, 1, pred));
  CHECK_NEAR(pred[0], 3.5, 1e-10);
  CHECK(isfinite(datamunge_fda_pspline_gcv(fit.observations, fit.effective_degrees_of_freedom, fit.residual_sum_of_squares)));
  double cv = 0;
  CHECK_OK(datamunge_fda_pspline_loo_cv(fit.residuals, 9, fit.leverage, 9, &cv));
  CHECK(cv < 1e-18);
  CHECK_STATUS(datamunge_fda_pspline_loo_cv(fit.residuals, 9, fit.leverage, 8, &cv), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_fda_PSplineFit_clear(&fit);

  /* Errors. */
  CHECK_STATUS(datamunge_fda_fit_pspline(x, 9, y, 8, &basis, 1.0, 2, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_pspline: x.size() must equal y.size()");
  CHECK_STATUS(datamunge_fda_fit_pspline(x, 9, y, 9, &basis, -1.0, 2, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_pspline: lambda must be finite and nonnegative");
  const double bad[1] = {NAN};
  CHECK_STATUS(datamunge_fda_pspline_predict(&basis, bad, 1, at, 1, pred), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_free(knots);
  return check_finish();
}
