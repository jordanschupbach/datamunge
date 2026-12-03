/** @file repeated_measures_anova_test.c
 *  @brief C tests of the repeated-measures F tests (datamunge/stats/repeated_measures_anova.h).
 */
#include <datamunge/stats/repeated_measures_anova.h>

#include "../check.h"

int main(void) {
  /* 6 subjects x 3 visits: subject offsets, a visit trend and deterministic noise. */
  double y[18];
  for (int i = 0; i < 6; ++i)
    for (int v = 0; v < 3; ++v) y[i * 3 + v] = 10.0 * i + 0.5 * v + 0.3 * ((i * 7 + v * 3) % 5) - 0.1 * v * v * (i % 2);
  datamunge_stats_RepeatedMeasuresANOVAResult r;
  CHECK_OK(datamunge_stats_repeated_measures_anova(datamunge_cmat_f64_of(y, 6, 3), &r));
  CHECK(r.f_statistic > 0);
  CHECK(r.uncorrected.epsilon == 1.0 && r.uncorrected.df_numerator == 2.0 && r.uncorrected.df_denominator == 10.0);
  CHECK(r.greenhouse_geisser.epsilon >= 0.5 && r.greenhouse_geisser.epsilon <= 1.0);
  CHECK(r.has_huynh_feldt && r.huynh_feldt.epsilon >= r.greenhouse_geisser.epsilon);
  CHECK(r.uncorrected.p_value >= 0 && r.uncorrected.p_value <= r.greenhouse_geisser.p_value + 1e-15);

  /* Two visits: a paired t test, F = t^2, with every correction equal to 1. */
  const double pair[] = {1, 2, 2, 5, 3, 3, 4, 7};
  CHECK_OK(datamunge_stats_repeated_measures_anova(datamunge_cmat_f64_of(pair, 4, 2), &r));
  /* differences 1, 3, 0, 3: mean 7/4, sd^2 = 2.25, t^2 = (7/4)^2 / (2.25 / 4) = 49/9 */
  CHECK_NEAR(r.f_statistic, 49.0 / 9.0, 1e-12);
  CHECK(r.greenhouse_geisser.epsilon == 1.0 && r.has_huynh_feldt && r.huynh_feldt.p_value == r.uncorrected.p_value);

  /* General overload: intercept versus nothing with one contrast reproduces the one-way test. */
  double full[4] = {1, 1, 1, 1};
  const double contrast[] = {1, -1};
  datamunge_stats_RepeatedMeasuresANOVAResult g;
  CHECK_OK(datamunge_stats_repeated_measures_anova_designs(datamunge_cmat_f64_of(pair, 4, 2), datamunge_cmat_f64_of(full, 4, 1),
                                                           datamunge_cmat_f64_of(full, 4, 0),
                                                           datamunge_cmat_f64_of(contrast, 1, 2), &g));
  CHECK_NEAR(g.f_statistic, r.f_statistic, 1e-12);

  const double bad[] = {1, -2};
  CHECK_STATUS(datamunge_stats_repeated_measures_anova_designs(datamunge_cmat_f64_of(pair, 4, 2),
                                                               datamunge_cmat_f64_of(full, 4, 1),
                                                               datamunge_cmat_f64_of(full, 4, 0),
                                                               datamunge_cmat_f64_of(bad, 1, 2), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "repeated-measures ANOVA: within-subject contrast must sum to zero");
  CHECK_STATUS(datamunge_stats_repeated_measures_anova(datamunge_cmat_f64_of(pair, 1, 2), &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "repeated-measures ANOVA: requires two subjects, two visits and finite responses");
  const double flat[] = {1, 1, 2, 2, 3, 3};
  CHECK_STATUS(datamunge_stats_repeated_measures_anova(datamunge_cmat_f64_of(flat, 3, 2), &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "repeated-measures ANOVA: zero residual contrast variation");
  CHECK_STATUS(datamunge_stats_repeated_measures_anova_designs(datamunge_cmat_f64_of(pair, 4, 2),
                                                               datamunge_cmat_f64_of(full, 4, 1),
                                                               datamunge_cmat_f64_of(full, 4, 1),
                                                               datamunge_cmat_f64_of(contrast, 1, 2), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "repeated-measures ANOVA: incompatible shapes or nonfinite data");
  return check_finish();
}
