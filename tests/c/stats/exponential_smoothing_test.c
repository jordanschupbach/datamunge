/** @file exponential_smoothing_test.c
 *  @brief C tests of Holt-Winters exponential smoothing. */
#include "../check.h"

#include <datamunge/stats/exponential_smoothing.h>

#include <math.h>

int main(void) {
  double y[24], fitted[24], residuals[24], level[24], trend[24], season[24], final_season[4], fc[8], se[8];
  datamunge_stats_ExponentialSmoothingOptions o = datamunge_stats_ExponentialSmoothingOptions_default();
  datamunge_stats_ExponentialSmoothingFit fit;
  size_t t;
  for (t = 0; t < 24; ++t) y[t] = 5.0;

  CHECK(o.de_population_size == 40 && o.de_max_generations == 250 && o.seed == 42 && o.alpha == -1.0);
  CHECK(datamunge_stats_exponential_smoothing_season_size(&o) == 0);

  /* Simple smoothing of a constant series with pinned alpha: no error at all. */
  o.alpha = 0.5;
  CHECK_OK(datamunge_stats_exponential_smoothing_fit(&o, y, 24, &fit, fitted, residuals, level, trend, season, final_season));
  CHECK(fit.warmup == 1 && fit.n == 24 && fit.free_params == 0);
  CHECK_NEAR(fit.sse, 0.0, 0);
  CHECK_NEAR(fit.final_level, 5.0, 0);
  CHECK(isnan(level[0]) && level[1] == 5.0 && trend[3] == 0.0);
  datamunge_stats_exponential_smoothing_forecast(&o, &fit, final_season, 3, fc);
  CHECK_NEAR(fc[0], 5.0, 0);
  CHECK_NEAR(fc[2], 5.0, 0);

  /* Linear series with a Holt trend fitted by differential evolution. */
  for (t = 0; t < 24; ++t) y[t] = 2.0 + 0.5 * (double)t + (t % 2 ? 0.01 : -0.01);
  o = datamunge_stats_ExponentialSmoothingOptions_default();
  o.trend = DATAMUNGE_STATS_TREND_TYPE_ADDITIVE;
  o.de_population_size = 15;
  o.de_max_generations = 60;
  CHECK_OK(datamunge_stats_exponential_smoothing_fit(&o, y, 24, &fit, fitted, residuals, level, trend, season, final_season));
  CHECK(fit.free_params == 2 && fit.warmup == 2);
  CHECK(fit.alpha > 0 && fit.alpha < 1 && fit.beta > 0 && fit.beta < 1);
  CHECK_NEAR(fit.sigma2, fit.sse / 22.0, 1e-15);
  CHECK_NEAR(fit.aic, -2.0 * fit.log_likelihood + 6.0, 1e-12);
  datamunge_stats_exponential_smoothing_forecast(&o, &fit, final_season, 4, fc);
  CHECK(fabs(fc[3] - (2.0 + 0.5 * 27.0)) < 0.2);
  CHECK_OK(datamunge_stats_exponential_smoothing_forecast_standard_errors(&o, &fit, 4, se));
  CHECK_NEAR(se[0], sqrt(fit.sigma2), 1e-15);
  CHECK(se[3] > se[0]);

  /* Additive seasonal model with every parameter pinned. */
  for (t = 0; t < 24; ++t) y[t] = 10.0 + (t % 4 == 0 ? 3.0 : t % 4 == 2 ? -3.0 : 0.0);
  o = datamunge_stats_ExponentialSmoothingOptions_default();
  o.seasonal = DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE;
  o.seasonal_period = 4;
  o.alpha = 0.2;
  o.gamma = 0.1;
  CHECK(datamunge_stats_exponential_smoothing_season_size(&o) == 4);
  CHECK_OK(datamunge_stats_exponential_smoothing_fit(&o, y, 24, &fit, fitted, residuals, level, trend, season, final_season));
  CHECK_NEAR(fit.sse, 0.0, 1e-20);
  CHECK_NEAR(final_season[0], 3.0, 1e-12);
  datamunge_stats_exponential_smoothing_forecast(&o, &fit, final_season, 4, fc);
  CHECK_NEAR(fc[0], 13.0, 1e-12);
  CHECK_NEAR(fc[2], 7.0, 1e-12);

  o.seasonal = DATAMUNGE_STATS_SEASONAL_TYPE_MULTIPLICATIVE;
  CHECK_STATUS(datamunge_stats_exponential_smoothing_forecast_standard_errors(&o, &fit, 2, se), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "ExponentialSmoothing::forecast_standard_errors: no closed form for multiplicative seasonality");
  o.seasonal_period = 1;
  CHECK_STATUS(datamunge_stats_exponential_smoothing_fit(&o, y, 24, &fit, fitted, residuals, level, trend, season, final_season),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "ExponentialSmoothing: seasonal_period must be at least 2 when seasonal smoothing is enabled");
  o.seasonal_period = 4;
  CHECK_STATUS(datamunge_stats_exponential_smoothing_fit(&o, y, 7, &fit, fitted, residuals, level, trend, season, final_season),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "ExponentialSmoothing: series too short for the requested trend/seasonal configuration");
  return check_finish();
}
