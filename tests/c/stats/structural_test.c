/** @file structural_test.c
 *  @brief C tests of structural time-series fits and forecasts. */
#include "../check.h"

#include <datamunge/stats/structural.h>

#include <math.h>

int main(void) {
  double y[48], mean[4], se[4];
  datamunge_stats_StructuralOptions o = datamunge_stats_StructuralOptions_default();
  datamunge_stats_StructuralFit fit = {0};
  size_t t;
  unsigned state = 12345;
  for (t = 0; t < 48; ++t) {
    state = state * 1103515245u + 12345u;
    y[t] = 10 + 0.5 * (double)t + 3.0 * (t % 4 == 0) + ((double)(state >> 16 & 0x7fff) / 32768.0 - 0.5);
  }
  y[7] = NAN;
  CHECK(o.max_iterations == 1000 && o.model == DATAMUNGE_STATS_STRUCTURAL_LOCAL_LEVEL);

  CHECK_OK(datamunge_stats_fit_structural(y, 48, NULL, &fit));
  CHECK(fit.state_size == 1 && fit.components == 1 && fit.n == 48);
  CHECK(fit.level_variance > 0 && isfinite(fit.log_likelihood));
  CHECK(isnan(fit.standardized_residuals[7]));
  CHECK_OK(datamunge_stats_forecast_structural(&fit, 3, mean, se));
  CHECK_NEAR(mean[0], mean[2], 0);
  CHECK(se[0] < se[1] && se[1] < se[2]);
  datamunge_stats_StructuralFit_clear(&fit);
  CHECK(fit.filtered == NULL);

  o.model = DATAMUNGE_STATS_STRUCTURAL_BASIC_SEASONAL;
  o.period = 4;
  CHECK_OK(datamunge_stats_fit_structural(y, 48, &o, &fit));
  CHECK(fit.state_size == 5 && fit.components == 3 && fit.period == 4);
  CHECK_OK(datamunge_stats_forecast_structural(&fit, 4, mean, se));
  CHECK(fabs(mean[0] - (10 + 0.5 * 48 + 3)) < 1.5);
  CHECK(fabs(mean[1] - (10 + 0.5 * 49)) < 1.5);
  CHECK_STATUS(datamunge_stats_forecast_structural(&fit, 0, mean, se), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "forecast_structural: horizon must be positive");
  fit.state_size = 2;
  CHECK_STATUS(datamunge_stats_forecast_structural(&fit, 1, mean, se), DATAMUNGE_INVALID_ARGUMENT);
  fit.state_size = 5;
  datamunge_stats_StructuralFit_clear(&fit);

  o.period = 1;
  CHECK_STATUS(datamunge_stats_fit_structural(y, 48, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_structural: the basic structural model needs period >= 2");
  y[0] = NAN;
  CHECK_STATUS(datamunge_stats_fit_structural(y, 48, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_structural: the first value must be observed");
  y[0] = 1;
  y[3] = INFINITY;
  CHECK_STATUS(datamunge_stats_fit_structural(y, 48, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_structural: values must be finite or NaN");
  datamunge_stats_StructuralFit_clear(NULL);
  return check_finish();
}
