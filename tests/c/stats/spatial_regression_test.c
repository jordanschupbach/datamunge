/* C tests for datamunge/stats/spatial_regression.h. */
#include <datamunge/stats/spatial_regression.h>

#include <math.h>

#include "../check.h"

enum { N = 12 };

int main(void) {
  /* Row-standardised path neighbours. */
  double w[N * N] = {0};
  for (int i = 0; i < N; ++i) {
    const int deg = (i > 0) + (i + 1 < N);
    if (i > 0) w[i * N + i - 1] = 1.0 / deg;
    if (i + 1 < N) w[i * N + i + 1] = 1.0 / deg;
  }
  double x[N * 2], y[N];
  for (int i = 0; i < N; ++i) {
    x[2 * i] = 1;
    x[2 * i + 1] = sin(0.9 * i);
    y[i] = 2 + 1.5 * x[2 * i + 1] + 0.3 * cos(2.3 * i);
  }
  const datamunge_stats_SpatialRegressionOptions opt = {NAN, NAN};
  datamunge_stats_SpatialRegressionResult r;
  CHECK_OK(datamunge_stats_spatial_lag_regression(y, N, datamunge_cmat_f64_of(x, N, 2), datamunge_cmat_f64_of(w, N, N),
                                                  &opt, &r));
  CHECK(r.p == 2 && r.n == N && r.impact_count == 2);
  /* Row-standardised symmetrisable W: eigenvalues in [-1, 1] so the bounds are -1 and 1. */
  CHECK_NEAR(r.upper, 1.0, 1e-9);
  CHECK_NEAR(r.lower, -1.0, 1e-9);
  CHECK(r.spatial_parameter > r.lower && r.spatial_parameter < r.upper);
  CHECK(r.lr_statistic >= 0 && r.lr_p_value <= 1);
  CHECK_NEAR(r.aic, -2 * r.log_likelihood + 8, 1e-9);
  CHECK_NEAR(r.impacts[1].indirect, r.impacts[1].total - r.impacts[1].direct, 1e-12);
  for (int i = 0; i < N; ++i) CHECK_NEAR(r.fitted[i] + r.residuals[i], y[i], 1e-12);
  datamunge_stats_SpatialRegressionResult_clear(&r);

  CHECK_OK(datamunge_stats_spatial_error_regression(y, N, datamunge_cmat_f64_of(x, N, 2),
                                                    datamunge_cmat_f64_of(w, N, N), &opt, &r));
  CHECK(r.impacts == NULL && r.impact_count == 0);
  CHECK_NEAR(r.coefficients[1], 1.5, 0.3);
  CHECK(r.standard_errors[0] > 0 && r.spatial_se > 0);
  datamunge_stats_SpatialRegressionResult_clear(&r);

  /* Errors. */
  const datamunge_stats_SpatialRegressionOptions empty = {0.5, 0.2};
  CHECK_STATUS(datamunge_stats_spatial_lag_regression(y, N, datamunge_cmat_f64_of(x, N, 2),
                                                      datamunge_cmat_f64_of(w, N, N), &empty, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial regression: the search interval is empty");
  w[0] = 1;
  CHECK_STATUS(datamunge_stats_spatial_lag_regression(y, N, datamunge_cmat_f64_of(x, N, 2),
                                                      datamunge_cmat_f64_of(w, N, N), &opt, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial regression: the weight diagonal must be zero");
  w[0] = 0;
  CHECK_STATUS(datamunge_stats_spatial_error_regression(y, 2, datamunge_cmat_f64_of(x, 2, 2),
                                                        datamunge_cmat_f64_of(w, 2, 2), &opt, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial regression: need n > p + 1 and matching y, X and W");
  for (int i = 0; i < N; ++i) x[2 * i + 1] = 1;
  CHECK_STATUS(datamunge_stats_spatial_lag_regression(y, N, datamunge_cmat_f64_of(x, N, 2),
                                                      datamunge_cmat_f64_of(w, N, N), &opt, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "spatial regression: the design matrix is rank deficient");
  return check_finish();
}
