/* C tests of datamunge/stats/panel_fixed_effects.h. */
#include "../check.h"

#include <datamunge/stats/panel_fixed_effects.h>

#include <math.h>

int main(void) {
  /* The documented 3 x 3 balanced panel. */
  const double x[9] = {0, 1, 0, 1, 0, 2, 0, 2, 1};
  const double y[9] = {1, 4, 3, 5, 2, 8, 4, 7, 6};
  const int64_t unit[9] = {1, 1, 1, 2, 2, 2, 3, 3, 3};
  const int64_t time[9] = {1, 2, 3, 1, 2, 3, 1, 2, 3};
  datamunge_stats_PanelFixedEffectsOptions o = datamunge_stats_PanelFixedEffectsOptions_default();
  datamunge_stats_PanelFixedEffectsFit fit = {0};
  datamunge_stats_PanelContrastResult t;
  size_t i;
  double total = 0;

  CHECK(o.clustering == DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT && o.finite_sample_adjustment == 1 &&
        o.tolerance == 1e-13 && o.max_iterations == 0);
  CHECK_OK(datamunge_stats_fit_two_way_fixed_effects(x, 9, 1, y, unit, time, o, &fit));
  CHECK(fit.residual_df == 3);
  CHECK(fit.fixed_effect_rank == 5);
  CHECK(fit.connected_components == 1);
  CHECK(fit.cluster_df == 2);
  CHECK(fit.nunits == 3 && fit.nperiods == 3);
  CHECK(fit.unit_levels[0] == 1 && fit.time_levels[2] == 3);
  CHECK_NEAR(fit.time_effects[0], 0, 0);
  /* Fitted + residual reproduces y, and the residuals sum to zero within each unit. */
  for (i = 0; i < 9; ++i) CHECK_NEAR(fit.fitted[i] + fit.residuals[i], y[i], 1e-12);
  for (i = 0; i < 3; ++i) total += fit.residuals[i];
  CHECK_NEAR(total, 0, 1e-12);
  /* Fitted values decompose into unit effect + period effect + slope x. */
  for (i = 0; i < 9; ++i)
    CHECK_NEAR(fit.fitted[i], fit.unit_effects[unit[i] - 1] + fit.time_effects[time[i] - 1] + fit.coefficients[0] * x[i],
               1e-12);
  CHECK(fit.covariance[0] > 0);

  {
    const double w[1] = {1};
    CHECK_OK(datamunge_stats_PanelFixedEffectsFit_test_contrast(fit.coefficients, 1, fit.covariance, 1, 1,
                                                                fit.cluster_df, w, 1, 0, &t));
    CHECK_NEAR(t.estimate, fit.coefficients[0], 0);
    CHECK_NEAR(t.standard_error, sqrt(fit.covariance[0]), 1e-15);
    CHECK(t.df == 2);
    CHECK(t.p_value > 0 && t.p_value < 1);
    CHECK_STATUS(datamunge_stats_PanelFixedEffectsFit_test_contrast(fit.coefficients, 1, fit.covariance, 1, 1,
                                                                    fit.cluster_df, w, 1, NAN, &t),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: invalid contrast or fitted model");
  }
  {
    const double zw[1] = {0};
    CHECK_STATUS(datamunge_stats_PanelFixedEffectsFit_test_contrast(fit.coefficients, 1, fit.covariance, 1, 1,
                                                                    fit.cluster_df, zw, 1, 0, &t),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: contrast variance must be positive");
  }
  datamunge_stats_PanelFixedEffectsFit_free(&fit);
  datamunge_stats_PanelFixedEffectsFit_free(NULL);

  /* Two-way clustering yields cluster_df = min(units, periods) - 1. */
  o.clustering = DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT_AND_TIME;
  CHECK_OK(datamunge_stats_fit_two_way_fixed_effects(x, 9, 1, y, unit, time, o, &fit));
  CHECK(fit.cluster_df == 2);
  datamunge_stats_PanelFixedEffectsFit_free(&fit);

  /* Errors. */
  o = datamunge_stats_PanelFixedEffectsOptions_default();
  o.tolerance = 0;
  CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(x, 9, 1, y, unit, time, o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "panel fixed effects: invalid data or solver controls");
  o = datamunge_stats_PanelFixedEffectsOptions_default();
  o.clustering = (datamunge_stats_PanelClustering)7;
  CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(x, 9, 1, y, unit, time, o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "panel fixed effects: unknown clustering option");
  o = datamunge_stats_PanelFixedEffectsOptions_default();
  {
    const int64_t one_unit[9] = {4, 4, 4, 4, 4, 4, 4, 4, 4};
    CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(x, 9, 1, y, one_unit, time, o, &fit),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: at least two clusters per dimension are required");
  }
  {
    const double unit_x[9] = {1, 1, 1, 2, 2, 2, 3, 3, 3};
    CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(unit_x, 9, 1, y, unit, time, o, &fit),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: constant slope predictor within units");
  }
  {
    const double x2[18] = {0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1};
    CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(x2, 9, 2, y, unit, time, o, &fit),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: aliased slopes after absorption");
  }
  {
    const int64_t time6[6] = {1, 2, 1, 2, 1, 2}, unit6[6] = {1, 1, 2, 2, 3, 3};
    const double x6[12] = {0, 1, 1, 0, 0, 2, 1, 1, 2, 0, 0, 3};
    /* Fixed-effect rank 3 + 2 - 1 = 4 leaves no residual df with two slopes. */
    CHECK_STATUS(datamunge_stats_fit_two_way_fixed_effects(x6, 6, 2, y, unit6, time6, o, &fit),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "panel fixed effects: insufficient residual degrees of freedom");
  }
  return check_finish();
}
