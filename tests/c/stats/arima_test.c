/** @file arima_test.c
 *  @brief C tests for stats/arima.h (white noise, differencing, forecasts, psi-weights, errors). */
#include "../check.h"

#include <datamunge/stats/arima.h>

int main(void) {
  datamunge_stats_ARIMAOptions o = datamunge_stats_ARIMAOptions_default();
  datamunge_stats_ARIMA        m;
  double                       y[12], f[3], psi[4], se[3];
  size_t                       i;

  CHECK(o.include_mean == 1 && o.de_population_size == 60 && o.de_max_generations == 400 && o.seed == 42);
  CHECK(o.coefficient_bound == 1.5);

  /* A linear trend with d = 1 and no AR/MA terms: w is constant 2; with no mean (d > 0) forecasts hold the last level. */
  for (i = 0; i < 12; ++i) y[i] = 1.0 + 2.0 * (double)i;
  o.d = 1;
  CHECK_OK(datamunge_stats_ARIMA_fit(y, 12, &o, &m));
  CHECK(m.n == 12 && m.w_size == 11 && m.n_used == 11 && m.mean == 0.0);
  CHECK(m.regular_diff_tail[0] == 23.0);
  CHECK(m.full_ar_size == 1 && m.full_ar_regression[0] == 1.0);
  CHECK_OK(datamunge_stats_ARIMA_forecast(&m, 3, f));
  CHECK(f[0] == 23.0 && f[1] == 23.0 && f[2] == 23.0); /* no drift term: the last level */
  CHECK_OK(datamunge_stats_ARIMA_psi_weights(&m, 4, psi));
  for (i = 0; i < 4; ++i) CHECK(psi[i] == 1.0); /* random walk: psi_j = 1 */
  CHECK_OK(datamunge_stats_ARIMA_forecast_with_intervals(&m, 3, f, se));
  CHECK_NEAR(se[2], sqrt(3.0 * m.sigma2), 1e-15);
  CHECK(m.residuals[0] == 0.0 && m.fitted[0] == 1.0 && m.residuals[5] == 2.0 && m.fitted[5] == 9.0);
  datamunge_stats_ARIMA_clear(&m);
  CHECK(m.w == NULL && m.n == 0);
  datamunge_stats_ARIMA_clear(NULL);

  /* AR(1) with a mean: coefficients stay in the box, statistics are consistent. */
  o   = datamunge_stats_ARIMAOptions_default();
  o.p = 1;
  o.de_population_size = 12;
  o.de_max_generations = 40;
  for (i = 0; i < 12; ++i) y[i] = (i % 3 == 0) ? 1.5 : (i % 3 == 1 ? -0.5 : 0.25);
  CHECK_OK(datamunge_stats_ARIMA_fit(y, 12, &o, &m));
  CHECK(m.phi[0] >= -1.5 && m.phi[0] <= 1.5 && m.combined_ar[0] == m.phi[0]);
  CHECK(m.n_used == 11 && m.sigma2 > 0);
  CHECK_NEAR(m.aic, -2.0 * m.log_likelihood + 6.0, 1e-12);
  CHECK_NEAR(m.bic, -2.0 * m.log_likelihood + log(11.0) * 3.0, 1e-12);
  datamunge_stats_ARIMA_clear(&m);

  /* Seasonal differencing keeps the last s values as the tail. */
  o                 = datamunge_stats_ARIMAOptions_default();
  o.seasonal_d      = 1;
  o.seasonal_period = 4;
  for (i = 0; i < 12; ++i) y[i] = (double)(i % 4) * 10.0 + (double)(i / 4);
  CHECK_OK(datamunge_stats_ARIMA_fit(y, 12, &o, &m));
  CHECK(m.w_size == 8 && m.w[0] == 1.0 && m.seasonal_diff_tail[3] == 32.0);
  CHECK_OK(datamunge_stats_ARIMA_forecast(&m, 3, f));
  CHECK(f[0] == 2.0 && f[1] == 12.0 && f[2] == 22.0);
  datamunge_stats_ARIMA_clear(&m);

  o.seasonal_period = 0;
  CHECK_STATUS(datamunge_stats_ARIMA_fit(y, 12, &o, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ARIMA: seasonal_period must be nonzero when a seasonal order is given");
  o = datamunge_stats_ARIMAOptions_default();
  o.d = 2;
  CHECK_STATUS(datamunge_stats_ARIMA_fit(y, 1, &o, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ARIMA: series too short for the requested differencing order");
  o.d = 0;
  o.p = 3;
  CHECK_STATUS(datamunge_stats_ARIMA_fit(y, 3, &o, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ARIMA: not enough observations (after differencing) for the requested AR order");
  o.de_population_size = 2;
  CHECK_STATUS(datamunge_stats_ARIMA_fit(y, 12, &o, &m), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
