/** @file cointegration_test.c
 *  @brief C tests for the Johansen test, VECM fits and forecasts (stats/cointegration.h). */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/cointegration.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static uint64_t state = 7;

static double uniform(void) {
  state = state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(state >> 11) * 0x1.0p-53;
}

/* n x 2 series: a random walk and a noisy multiple of it. */
static void cointegrated(double* y, size_t n, double factor) {
  y[0] = 0;
  y[1] = 0;
  for (size_t t = 1; t < n; ++t) {
    y[2 * t] = y[2 * (t - 1)] + uniform() - .5;
    y[2 * t + 1] = factor * y[2 * t] + uniform() - .5;
  }
}

int main(void) {
  enum { N = 300 };
  double* y = (double*)malloc(N * 2 * sizeof(double));
  cointegrated(y, N, 2.0);
  const datamunge_cmat_f64 view = datamunge_cmat_f64_of(y, N, 2);

  /* Johansen test. */
  datamunge_stats_JohansenTest j;
  datamunge_stats_JohansenOptions jo = {DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_CONSTANT, 1};
  CHECK_OK(datamunge_stats_johansen_test(view, jo, &j));
  CHECK(j.variables == 2);
  CHECK(j.observations == N - 2);
  CHECK(j.eigenvalues[0] >= j.eigenvalues[1] && j.eigenvalues[1] >= 0 && j.eigenvalues[0] < 1);
  CHECK(j.trace_rank == 1);
  CHECK(j.max_eigenvalue_rank == 1);
  CHECK_NEAR(j.trace[1], j.max_eigenvalue[1], 0);
  CHECK_NEAR(j.trace[0], j.max_eigenvalue[0] + j.max_eigenvalue[1], 1e-9);
  CHECK_NEAR(j.max_eigenvalue[0], -(double)(N - 2) * log1p(-j.eigenvalues[0]), 1e-9);
  CHECK(j.trace_critical[0] == 13.4294 && j.trace_critical[1] == 15.4943 && j.trace_critical[2] == 19.9349);
  CHECK(j.trace_critical[3] == 2.7055 && j.max_eigenvalue_critical[1] == 14.2639);
  for (size_t c = 0; c < 2; ++c) CHECK(j.eigenvectors[c] > 0 || (j.eigenvectors[c] == 0 && j.eigenvectors[2 + c] > 0));
  datamunge_stats_JohansenTest_clear(&j);
  CHECK(j.eigenvalues == NULL && j.variables == 0);
  datamunge_stats_JohansenTest_clear(NULL);

  /* Without deterministic terms and with a trend the tables change. */
  jo.deterministic = DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_NONE;
  CHECK_OK(datamunge_stats_johansen_test(view, jo, &j));
  CHECK(j.trace_critical[0] == 10.4741);
  datamunge_stats_JohansenTest_clear(&j);
  jo.deterministic = DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_LINEAR;
  jo.lagged_differences = 0;
  CHECK_OK(datamunge_stats_johansen_test(view, jo, &j));
  CHECK(j.trace_critical[0] == 16.1619 && j.observations == N - 1);
  datamunge_stats_JohansenTest_clear(&j);

  /* Johansen errors. */
  CHECK_STATUS(datamunge_stats_johansen_test(datamunge_cmat_f64_of(y, N, 1), jo, &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "johansen_test: need at least two series");
  CHECK_STATUS(datamunge_stats_johansen_test(datamunge_cmat_f64_of(y, 5, 2), jo, &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "johansen_test: too few observations");
  const double saved = y[7];
  y[7] = NAN;
  CHECK_STATUS(datamunge_stats_johansen_test(view, jo, &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "johansen_test: observations must be finite");
  y[7] = saved;
  {
    double* dup = (double*)malloc(N * 2 * sizeof(double));
    for (size_t t = 0; t < N; ++t) dup[2 * t] = dup[2 * t + 1] = y[2 * t];
    CHECK_STATUS(datamunge_stats_johansen_test(datamunge_cmat_f64_of(dup, N, 2), jo, &j), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "cointegration: singular moment matrix (collinear data?)");
    free(dup);
  }

  /* VECM. */
  datamunge_stats_VecmModel v;
  datamunge_stats_VecmOptions vo = {1, 1, DATAMUNGE_STATS_VECM_TERM_OUTSIDE, DATAMUNGE_STATS_VECM_TERM_NONE};
  CHECK_OK(datamunge_stats_fit_vecm(view, vo, &v));
  CHECK(v.variables == 2 && v.rank == 1 && v.observations == N - 2);
  CHECK(v.deterministic_inside == 0 && v.deterministic_outside == 1);
  CHECK(v.beta[0] == 1);
  CHECK_NEAR(v.beta[1], -0.5, 0.02); /* y1 - 2 y0 = noise: beta = (1, -1/2) */
  CHECK(v.beta_standard_errors[0] == 0 && v.beta_standard_errors[1] > 0);
  CHECK(v.alpha_standard_errors[0] > 0);
  CHECK(isfinite(v.log_likelihood));
  {
    double mean0 = 0, mean1 = 0;
    for (size_t t = 0; t < v.observations; ++t) {
      mean0 += v.residuals[2 * t];
      mean1 += v.residuals[2 * t + 1];
    }
    CHECK_NEAR(mean0, 0, 1e-9);
    CHECK_NEAR(mean1, 0, 1e-9);
    double s00 = 0;
    for (size_t t = 0; t < v.observations; ++t) s00 += v.residuals[2 * t] * v.residuals[2 * t];
    CHECK_NEAR(v.sigma[0], s00 / (double)v.observations, 1e-12);
    CHECK_NEAR(v.sigma[1], v.sigma[2], 0);
  }
  /* A_1 + A_2 = I + alpha beta'. */
  for (size_t i = 0; i < 2; ++i)
    for (size_t c = 0; c < 2; ++c)
      CHECK_NEAR(v.var_coefficients[2 * i + c] + v.var_coefficients[4 + 2 * i + c],
                 (i == c ? 1.0 : 0.0) + v.alpha[i] * v.beta[c], 1e-12);
  CHECK(v.history[0] == y[2 * (N - 2)] && v.history[3] == y[2 * N - 1]);

  /* One-step forecast by hand. */
  double f[6];
  CHECK_OK(datamunge_stats_VecmModel_forecast(&v, 3, datamunge_mat_f64_of(f, 3, 2)));
  for (size_t i = 0; i < 2; ++i) {
    double e = v.deterministic[i];
    for (size_t c = 0; c < 2; ++c) e += v.var_coefficients[2 * i + c] * v.history[2 + c] + v.var_coefficients[4 + 2 * i + c] * v.history[c];
    CHECK_NEAR(f[i], e, 1e-12);
  }
  CHECK_STATUS(datamunge_stats_VecmModel_forecast(&v, 0, datamunge_mat_f64_of(f, 0, 2)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "forecast_vecm: horizon must be positive");
  CHECK_STATUS(datamunge_stats_VecmModel_forecast(&v, 2, datamunge_mat_f64_of(f, 3, 2)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "forecast_vecm: output must be horizon by K");
  {
    datamunge_stats_VecmForecastModel fm = {2, 1, 1, v.observations, DATAMUNGE_STATS_VECM_TERM_NONE,
                                            DATAMUNGE_STATS_VECM_TERM_NONE, datamunge_cmat_f64_of(v.alpha, 2, 1),
                                            datamunge_cmat_f64_of(NULL, 0, 0), datamunge_cmat_f64_of(NULL, 0, 0),
                                            datamunge_cmat_f64_of(v.history, 1, 2), NULL};
    CHECK_STATUS(datamunge_stats_forecast_vecm(&fm, 1, datamunge_mat_f64_of(f, 1, 2)), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "forecast_vecm: model matrices are smaller than its dimensions");
  }
  datamunge_stats_VecmModel_clear(&v);
  CHECK(v.alpha == NULL);
  datamunge_stats_VecmModel_clear(NULL);

  /* Restricted constant and trend. */
  vo.constant = DATAMUNGE_STATS_VECM_TERM_INSIDE;
  vo.trend = DATAMUNGE_STATS_VECM_TERM_INSIDE;
  vo.lagged_differences = 2;
  CHECK_OK(datamunge_stats_fit_vecm(view, vo, &v));
  CHECK(v.deterministic_inside == 2 && v.deterministic_outside == 0 && v.observations == N - 3);
  CHECK(v.beta_deterministic_standard_errors[0] > 0);
  CHECK_OK(datamunge_stats_VecmModel_forecast(&v, 3, datamunge_mat_f64_of(f, 3, 2)));
  CHECK(isfinite(f[5]));
  datamunge_stats_VecmModel_clear(&v);

  /* VECM errors. */
  vo.rank = 2;
  CHECK_STATUS(datamunge_stats_fit_vecm(view, vo, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_vecm: rank must lie in 1..K-1");
  vo.rank = 1;
  CHECK_STATUS(datamunge_stats_fit_vecm(datamunge_cmat_f64_of(y, 8, 2), vo, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_vecm: too few observations");
  CHECK_STATUS(datamunge_stats_fit_vecm(datamunge_cmat_f64_of(y, N, 1), vo, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_vecm: need at least two series");
  y[3] = INFINITY;
  CHECK_STATUS(datamunge_stats_fit_vecm(view, vo, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_vecm: observations must be finite");

  free(y);
  return check_finish();
}
