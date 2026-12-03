/* C tests for datamunge/stats/gage_rr.h. */
#include <datamunge/stats/gage_rr.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* 3 parts x 2 operators x 2 replicates: part effects 0, 10, 20; operator 2 reads +1; noise +-0.5. */
  double v[12];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 2; ++k) v[(i * 2 + j) * 2 + k] = 10.0 * i + j + (k ? 0.5 : -0.5);
  datamunge_stats_GageOptions o = {NAN, 6.0, 0.25};
  datamunge_stats_GageStudy g;
  CHECK_OK(datamunge_stats_gage_rr(v, 12, 3, 2, 2, &o, &g));
  CHECK(g.parts == 3 && g.operators == 2 && g.replicates == 2);
  /* No interaction: sspo = 0, pooled into repeatability. */
  CHECK(g.interaction_pooled && g.anova_count == 3);
  CHECK_STR(g.anova[2].source, "Repeatability");
  CHECK_NEAR(g.anova[0].sum_of_squares, 4 * 200.0, 1e-9); /* 2*2*((0-10)^2+0+(20-10)^2) */
  CHECK_NEAR(g.anova[1].sum_of_squares, 6 * 0.25 * 2, 1e-12);
  CHECK_NEAR(g.anova[2].sum_of_squares, 12 * 0.25, 1e-12);
  CHECK(isnan(g.anova[2].f) && isnan(g.anova[2].p_value));
  CHECK_STR(g.components[0].source, "Total Gage R&R");
  CHECK_STR(g.components[6].source, "Total Variation");
  CHECK_NEAR(g.components[0].variance, g.components[1].variance + g.components[2].variance, 1e-12);
  CHECK_NEAR(g.components[6].percent_contribution, 100.0, 1e-12);
  CHECK(isnan(g.components[0].percent_tolerance));
  CHECK(g.distinct_categories >= 1);
  o.tolerance = 60.0;
  CHECK_OK(datamunge_stats_gage_rr(v, 12, 3, 2, 2, &o, &g));
  CHECK_NEAR(g.components[0].percent_tolerance, 100 * 6 * g.components[0].sd / 60.0, 1e-12);
  /* Never pool. */
  o.pool_interaction_above = 1.0;
  CHECK_OK(datamunge_stats_gage_rr(v, 12, 3, 2, 2, &o, &g));
  CHECK(!g.interaction_pooled && g.anova_count == 4);
  CHECK_STR(g.anova[2].source, "Part x Operator");
  /* Errors. */
  CHECK_STATUS(datamunge_stats_gage_rr(v, 12, 1, 2, 2, &o, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gage_rr: need at least 2 parts, 2 operators and 2 replicates");
  CHECK_STATUS(datamunge_stats_gage_rr(v, 11, 3, 2, 2, &o, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gage_rr: need parts x operators x replicates finite values");
  o.tolerance = -1;
  CHECK_STATUS(datamunge_stats_gage_rr(v, 12, 3, 2, 2, &o, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gage_rr: multiplier and tolerance must be positive");
  o.tolerance = NAN;
  double c[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_gage_rr(c, 8, 2, 2, 2, &o, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gage_rr: the measurements do not vary");
  return check_finish();
}
