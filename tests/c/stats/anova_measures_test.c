/* C tests for stats/anova_measures (effect sizes and intraclass correlations). */
#include <datamunge/stats/anova_measures.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_AnovaEffectSizes      es;
  datamunge_stats_IntraclassCorrelation icc;
  /* Perfectly consistent raters offset by one: consistency ICC 1, absolute agreement below 1. */
  const double ratings[8] = {1, 2, 2, 3, 3, 4, 4, 5};
  const double flat[4]    = {1, 1, 1, 1};
  const double bad[4]     = {1, 2, NAN, 3};
  datamunge_cmat_f64 m = datamunge_cmat_f64_of(ratings, 4, 2);

  /* term 30, residual 70, total 100, df 2 and 20: mean error 0.035. */
  CHECK_OK(datamunge_stats_anova_effect_sizes(30, 70, 100, 2, 20, &es));
  CHECK_NEAR(es.eta_squared, 0.3, 1e-15);
  CHECK_NEAR(es.partial_eta_squared, 0.3, 1e-15);
  CHECK_NEAR(es.omega_squared, (0.3 - 2 * 0.035) / 1.035, 1e-15);
  CHECK_NEAR(es.partial_omega_squared, (0.3 - 2 * 0.035) / 1.035, 1e-15);
  CHECK_STATUS(datamunge_stats_anova_effect_sizes(30, 70, 0, 2, 20, &es), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ANOVA effect sizes: invalid sum of squares or degrees of freedom");

  CHECK_OK(datamunge_stats_intraclass_correlation(m, DATAMUNGE_STATS_ICC_TWO_WAY_MIXED, DATAMUNGE_STATS_ICC_CONSISTENCY,
                                                  DATAMUNGE_STATS_ICC_SINGLE, &icc));
  CHECK_NEAR(icc.estimate, 1.0, 1e-15);
  CHECK(icc.targets == 4 && icc.raters == 2 && icc.model == DATAMUNGE_STATS_ICC_TWO_WAY_MIXED);
  CHECK_OK(datamunge_stats_intraclass_correlation(m, DATAMUNGE_STATS_ICC_TWO_WAY_RANDOM,
                                                  DATAMUNGE_STATS_ICC_ABSOLUTE_AGREEMENT, DATAMUNGE_STATS_ICC_SINGLE,
                                                  &icc));
  CHECK(icc.estimate < 1.0 && icc.estimate > 0.5);
  CHECK_STATUS(datamunge_stats_intraclass_correlation(m, DATAMUNGE_STATS_ICC_ONE_WAY_RANDOM,
                                                      DATAMUNGE_STATS_ICC_CONSISTENCY, DATAMUNGE_STATS_ICC_SINGLE, &icc),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICC: invalid model, definition, unit or dimensions");
  CHECK_STATUS(datamunge_stats_intraclass_correlation(datamunge_cmat_f64_of(flat, 2, 2),
                                                      DATAMUNGE_STATS_ICC_TWO_WAY_MIXED, DATAMUNGE_STATS_ICC_CONSISTENCY,
                                                      DATAMUNGE_STATS_ICC_SINGLE, &icc),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICC: no variation for the selected definition");
  CHECK_STATUS(datamunge_stats_intraclass_correlation(datamunge_cmat_f64_of(bad, 2, 2),
                                                      DATAMUNGE_STATS_ICC_TWO_WAY_MIXED, DATAMUNGE_STATS_ICC_CONSISTENCY,
                                                      DATAMUNGE_STATS_ICC_SINGLE, &icc),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICC: ratings must be finite");
  return check_finish();
}
