/** @file garch_test.c
 *  @brief C tests for the ARCH-LM test, GARCH fits and variance forecasts (stats/garch.h). */
#include "../check.h"

#include <datamunge/stats/garch.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static uint64_t state = 11;

static double uniform(void) {
  state = state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(state >> 11) * 0x1.0p-53;
}

int main(void) {
  enum { N = 2000 };
  double* y = (double*)malloc(N * sizeof(double));
  double* iid = (double*)malloc(N * sizeof(double));
  {
    double s2 = 1, e = 0;
    for (size_t t = 0; t < N; ++t) {
      s2 = .1 + .2 * e * e + .7 * s2;
      e = sqrt(s2) * sqrt(12.0) * (uniform() - .5);
      y[t] = e;
      iid[t] = uniform() - .5;
    }
  }

  /* ARCH-LM. */
  datamunge_stats_ArchLmTest a;
  CHECK_OK(datamunge_stats_arch_lm_test(y, N, 4, 0, &a));
  CHECK(a.lags == 4 && a.observations == N - 4);
  CHECK(a.lm > 0 && a.lm_p_value < 1e-6 && a.f > 0 && a.f_p_value < 1e-6);
  CHECK_OK(datamunge_stats_arch_lm_test(iid, N, 4, 0, &a));
  CHECK(a.lm_p_value > 1e-3 && a.lm_p_value <= 1 && a.f_p_value > 1e-3);
  {
    datamunge_stats_ArchLmTest b;
    CHECK_OK(datamunge_stats_arch_lm_test(iid, N, 4, 2, &b));
    CHECK_NEAR(b.lm, a.lm * (double)(N - 6) / (double)(N - 4), 1e-12);
    CHECK(b.f == a.f);
  }
  CHECK_STATUS(datamunge_stats_arch_lm_test(y, N, 0, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arch_lm_test: need at least one lag");
  CHECK_STATUS(datamunge_stats_arch_lm_test(y, 10, 4, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arch_lm_test: too few observations for the lags");
  {
    double alt[40];
    for (size_t t = 0; t < 40; ++t) alt[t] = t % 2 ? 1.0 : -1.0;
    CHECK_STATUS(datamunge_stats_arch_lm_test(alt, 40, 2, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "garch: singular information matrix");
    alt[3] = NAN;
    CHECK_STATUS(datamunge_stats_arch_lm_test(alt, 40, 2, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "arch_lm_test: residuals must be finite");
  }

  /* GARCH(1, 1) with a constant mean. */
  datamunge_stats_GarchFit f;
  datamunge_stats_GarchOptions o = {1, 1, DATAMUNGE_STATS_GARCH_MEAN_CONSTANT, 1000};
  CHECK_OK(datamunge_stats_fit_garch(y, N, o, &f));
  CHECK(f.arch_order == 1 && f.garch_order == 1 && f.parameter_count == 4 && f.observations == N);
  CHECK_NEAR(f.persistence, .9, .08);
  CHECK_NEAR(f.alpha[0], .2, .08);
  CHECK(f.omega > 0 && f.persistence < 1);
  CHECK(f.parameters[0] == f.mu && f.parameters[1] == f.omega && f.parameters[2] == f.alpha[0] &&
        f.parameters[3] == f.beta[0]);
  CHECK(f.persistence == f.alpha[0] + f.beta[0]);
  CHECK(f.unconditional_variance == f.omega / (1 - f.persistence));
  CHECK(f.aic == -2 * f.log_likelihood + 8);
  CHECK(f.bic == -2 * f.log_likelihood + 4 * log((double)N));
  CHECK(f.conditional_variance[0] == f.omega + f.alpha[0] * f.backcast + f.beta[0] * f.backcast);
  CHECK(f.residuals[5] == y[5] - f.mu);
  CHECK(f.standardized_residuals[5] == f.residuals[5] / sqrt(f.conditional_variance[5]));
  for (size_t i = 0; i < 4; ++i) CHECK(f.standard_errors[i] > 0 && f.classical_standard_errors[i] > 0);
  CHECK(f.converged);

  /* Forecasts converge to the unconditional variance. */
  double out[400];
  CHECK_OK(datamunge_stats_forecast_garch_variance(f.omega, f.alpha, 1, f.beta, 1, f.residuals, N,
                                                   f.conditional_variance, N, f.backcast, 400, out));
  CHECK_NEAR(out[0], f.omega + f.alpha[0] * f.residuals[N - 1] * f.residuals[N - 1] +
                         f.beta[0] * f.conditional_variance[N - 1], 1e-15);
  CHECK_NEAR(out[399], f.unconditional_variance, 1e-6 * f.unconditional_variance);
  datamunge_stats_GarchFit_clear(&f);
  CHECK(f.alpha == NULL && f.observations == 0);
  datamunge_stats_GarchFit_clear(NULL);

  /* ARCH(2) with zero mean. */
  o.arch_order = 2;
  o.garch_order = 0;
  o.mean = DATAMUNGE_STATS_GARCH_MEAN_ZERO;
  CHECK_OK(datamunge_stats_fit_garch(y, N, o, &f));
  CHECK(f.mu == 0 && f.parameter_count == 3 && f.residuals[7] == y[7]);
  datamunge_stats_GarchFit_clear(&f);

  /* Closed-form forecasts. */
  {
    const double alpha = .1, beta = .8, e = 2, s2 = 1;
    CHECK_OK(datamunge_stats_forecast_garch_variance(.1, &alpha, 1, &beta, 1, &e, 1, &s2, 1, 0, 2, out));
    CHECK_NEAR(out[0], 1.3, 1e-15);
    CHECK_NEAR(out[1], .1 + .9 * 1.3, 1e-15);
    CHECK_OK(datamunge_stats_forecast_garch_variance(.1, &alpha, 1, &beta, 1, NULL, 0, NULL, 0, 2.0, 1, out));
    CHECK_NEAR(out[0], .1 + .9 * 2.0, 1e-15);
    CHECK_STATUS(datamunge_stats_forecast_garch_variance(.1, &alpha, 1, &beta, 1, &e, 1, &s2, 1, 0, 0, out),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "forecast_garch_variance: horizon must be positive");
    CHECK_STATUS(datamunge_stats_forecast_garch_variance(.1, &alpha, 1, &beta, 1, &e, 1, NULL, 0, 0, 1, out),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "forecast_garch_variance: fewer conditional variances than residuals");
  }

  /* Fit errors. */
  o.arch_order = 0;
  CHECK_STATUS(datamunge_stats_fit_garch(y, N, o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_garch: arch_order must be positive");
  o.arch_order = 1;
  CHECK_STATUS(datamunge_stats_fit_garch(y, 11, o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_garch: too few observations");
  {
    double c[30];
    for (size_t t = 0; t < 30; ++t) c[t] = 0;
    CHECK_STATUS(datamunge_stats_fit_garch(c, 30, o, &f), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "fit_garch: data have no variation");
  }
  y[9] = INFINITY;
  CHECK_STATUS(datamunge_stats_fit_garch(y, N, o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_garch: data must be finite");

  free(y);
  free(iid);
  return check_finish();
}
