/** @file gls_test.c
 *  @brief C tests for generalized least squares (gls.h). */
#include <datamunge/stats/gls.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Identity covariance: ordinary least squares of y = 1 + 2 x. */
  const double x[8] = {1, 0, 1, 1, 1, 2, 1, 3};
  const double y[4] = {1.1, 2.9, 5.1, 6.9};
  const double eye[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  datamunge_stats_GeneralizedLeastSquaresResult r;
  CHECK_OK(datamunge_stats_generalized_least_squares(datamunge_cmat_f64_of(x, 4, 2), y, 4, datamunge_cmat_f64_of(eye, 4, 4), &r));
  CHECK(r.p == 2 && r.n == 4);
  CHECK_NEAR(r.coefficients[0], 1.06, 1e-12);
  CHECK_NEAR(r.coefficients[1], 1.96, 1e-12);
  /* (X'X)^{-1} = [[0.7, -0.3], [-0.3, 0.2]] */
  CHECK_NEAR(r.covariance[0], 0.7, 1e-12);
  CHECK_NEAR(r.covariance[1], -0.3, 1e-12);
  CHECK(r.covariance[1] == r.covariance[2]);
  double ss = 0;
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(r.fitted[i] + r.residuals[i], y[i], 1e-12);
    ss += r.residuals[i] * r.residuals[i];
  }
  CHECK_NEAR(r.log_likelihood, -0.5 * (4 * log(2 * 3.14159265358979323846) + ss), 1e-12);
  datamunge_stats_GeneralizedLeastSquaresResult_clear(&r);

  /* Structured GLS with AR(1) on one block. */
  const double y8[8] = {0.3, 0.9, 1.4, 1.2, 0.4, -0.2, 0.1, 0.8};
  const double x8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const datamunge_stats_StructuredGlsOptions o = {NULL, 0, 1e-9, 100, 1e-8};
  datamunge_stats_StructuredGlsResult s;
  CHECK_OK(datamunge_stats_structured_gls(datamunge_cmat_f64_of(x8, 8, 1), y8, 8, DATAMUNGE_STATS_GLS_CORRELATION_AR1, &o, &s));
  CHECK(s.correlation > 0 && s.correlation < 1);
  CHECK(s.residual_variance > 0);
  CHECK(s.fit.p == 1 && s.fit.n == 8);
  datamunge_stats_GeneralizedLeastSquaresResult_clear(&s.fit);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_generalized_least_squares(datamunge_cmat_f64_of(x, 4, 2), y, 3, datamunge_cmat_f64_of(eye, 4, 4), &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLS: invalid design or response");
  const double asym[16] = {1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  CHECK_STATUS(datamunge_stats_generalized_least_squares(datamunge_cmat_f64_of(x, 4, 2), y, 4, datamunge_cmat_f64_of(asym, 4, 4), &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLS: covariance must be finite and symmetric");
  const int64_t singles[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  const datamunge_stats_StructuredGlsOptions os = {singles, 8, 1e-9, 100, 1e-8};
  CHECK_STATUS(datamunge_stats_structured_gls(datamunge_cmat_f64_of(x8, 8, 1), y8, 8, DATAMUNGE_STATS_GLS_CORRELATION_AR1, &os, &s),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "GLS: correlation requires repeated observations within a block");
  CHECK_STATUS(datamunge_stats_structured_gls(datamunge_cmat_f64_of(x8, 8, 1), y8, 8, 5, &o, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
