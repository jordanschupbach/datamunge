/** @file standardized_effects_test.c
 *  @brief C tests for standardized mean differences. */
#include <datamunge/stats/standardized_effects.h>

#include "../check.h"

int main(void) {
  /* Sample 1..5: mean 3, sd sqrt(2.5); d = 3 / sqrt(2.5). */
  const double x[] = {1, 2, 3, 4, 5};
  datamunge_stats_StandardizedMeanDifference r;
  CHECK_OK(datamunge_stats_one_sample_standardized_mean_difference(x, 5, 0, .95, &r));
  CHECK_NEAR(r.cohen_d, 3 / sqrt(2.5), 1e-14);
  CHECK_NEAR(r.standardizer, sqrt(2.5), 1e-15);
  CHECK(r.degrees_of_freedom == 4 && r.has_hedges_g && r.hedges_g < r.cohen_d);
  CHECK(r.standardization == DATAMUNGE_STATS_STANDARDIZATION_SAMPLE_SD);
  CHECK(r.lower < r.cohen_d && r.cohen_d < r.upper);
  /* Hedges' J at df = 4: Gamma(2) / (sqrt(2) Gamma(1.5)) = 0.7979. */
  CHECK_NEAR(r.hedges_g / r.cohen_d, 1 / (sqrt(2.0) * 0.886226925452758), 1e-12);

  /* Scale invariance. */
  double tiny[5];
  for (int i = 0; i < 5; ++i) tiny[i] = x[i] * 1e-300;
  datamunge_stats_StandardizedMeanDifference s;
  CHECK_OK(datamunge_stats_one_sample_standardized_mean_difference(tiny, 5, 0, .95, &s));
  CHECK_NEAR(s.cohen_d, r.cohen_d, 1e-14);

  const double y[] = {0, 2, 2, 4, 6};
  CHECK_OK(datamunge_stats_paired_standardized_mean_difference(x, 5, y, 5, .9, &r));
  CHECK(r.standardization == DATAMUNGE_STATS_STANDARDIZATION_PAIRED_DIFFERENCE_SD);
  CHECK_NEAR(r.cohen_d, 0.2 / sqrt(0.7), 1e-14); /* differences 1,0,1,0,-1 */
  CHECK_OK(datamunge_stats_pooled_standardized_mean_difference(x, 5, y, 5, .9, &r));
  CHECK(r.degrees_of_freedom == 8 && r.standardization == DATAMUNGE_STATS_STANDARDIZATION_POOLED_SD);
  CHECK_NEAR(r.cohen_d, 0.2 / sqrt((2.5 + 5.2) / 2), 1e-14);

  const double two[] = {1, 3};
  CHECK_OK(datamunge_stats_one_sample_standardized_mean_difference(two, 2, 0, .95, &r));
  CHECK(!r.has_hedges_g && r.degrees_of_freedom == 1);

  const double flat[] = {2, 2, 2};
  CHECK_STATUS(datamunge_stats_one_sample_standardized_mean_difference(flat, 3, 0, .95, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "standardized mean difference: standard deviation must be positive");
  CHECK_STATUS(datamunge_stats_paired_standardized_mean_difference(x, 5, y, 4, .95, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "standardized mean difference: paired samples must have equal lengths");
  CHECK_STATUS(datamunge_stats_one_sample_standardized_mean_difference(x, 5, INFINITY, .95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
