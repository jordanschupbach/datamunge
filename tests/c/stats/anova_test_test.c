/** @file anova_test_test.c
 *  @brief C tests of the classical one-way tests (stats/anova_test.h). */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/anova_test.h>

int main(void) {
  const double v[6] = {1, 2, 3, 4, 5, 6};
  const size_t sizes[2] = {3, 3};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_GamesHowellComparison* gh = NULL;
  datamunge_stats_DunnComparison* dunn = NULL;
  size_t m = 0;

  /* Group means 2 and 5: SSB = 13.5, SSW = 4, F = 13.5 on (1, 4). */
  CHECK_OK(datamunge_stats_one_way_anova(v, 6, sizes, 2, &r));
  CHECK_NEAR(r.statistic, 13.5, 1e-12);
  CHECK(r.parameter1 == 1 && r.parameter2 == 4);
  CHECK(r.p_value > 0 && r.p_value < 0.05);
  CHECK_STR(r.method, "One-way analysis of means");
  datamunge_stats_HypothesisTestResult_clear(&r);

  /* Two equal-size equal-variance groups: Welch F = t^2 = 13.5 on (1, 4). */
  CHECK_OK(datamunge_stats_welch_anova(v, 6, sizes, 2, &r));
  CHECK_NEAR(r.statistic, 13.5, 1e-12);
  CHECK_NEAR(r.parameter2, 4, 1e-12);
  CHECK_STR(r.method, "Welch one-way analysis of means");
  datamunge_stats_HypothesisTestResult_clear(&r);

  /* Equal variances: Bartlett statistic 0, p = 1. */
  CHECK_OK(datamunge_stats_bartlett_test(v, 6, sizes, 2, &r));
  CHECK_NEAR(r.statistic, 0, 1e-12);
  CHECK_NEAR(r.p_value, 1, 1e-9);
  datamunge_stats_HypothesisTestResult_clear(&r);

  /* Identical deviation patterns: Levene F = 0. */
  CHECK_OK(datamunge_stats_levene_test(v, 6, sizes, 2, 0, &r));
  CHECK_NEAR(r.statistic, 0, 1e-15);
  CHECK_STR(r.method, "Levene test of equal variances");
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_OK(datamunge_stats_levene_test(v, 6, sizes, 2, 1, &r));
  CHECK_STR(r.method, "Brown-Forsythe test of equal variances");
  datamunge_stats_HypothesisTestResult_clear(&r);

  CHECK_OK(datamunge_stats_fligner_killeen_test(v, 6, sizes, 2, &r));
  CHECK(r.p_value >= 0 && r.p_value <= 1);
  datamunge_stats_HypothesisTestResult_clear(&r);

  /* Ranks 1..6: H = 12/42 (36/3 + 225/3) - 21 = 27/7. */
  CHECK_OK(datamunge_stats_kruskal_wallis_test(v, 6, sizes, 2, &r));
  CHECK_NEAR(r.statistic, 27.0 / 7, 1e-12);
  CHECK(r.parameter1 == 1);
  datamunge_stats_HypothesisTestResult_clear(&r);

  CHECK_OK(datamunge_stats_games_howell(v, 6, sizes, 2, 0.95, &gh, &m));
  CHECK(m == 1 && gh[0].group1 == 1 && gh[0].group2 == 0);
  CHECK_NEAR(gh[0].difference, 3, 1e-15);
  CHECK_NEAR(gh[0].degrees_of_freedom, 4, 1e-12);
  CHECK(gh[0].lower < 3 && gh[0].upper > 3);
  datamunge_free(gh);

  CHECK_OK(datamunge_stats_dunn_test(v, 6, sizes, 2, DATAMUNGE_STATS_P_ADJUST_HOLM, &dunn, &m));
  CHECK(m == 1);
  CHECK_NEAR(dunn[0].rank_difference, 3, 1e-15);
  CHECK_NEAR(dunn[0].p_adjusted, dunn[0].p_value, 0);
  datamunge_free(dunn);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_one_way_anova(v, 6, sizes, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_way_anova: need at least 2 groups");
  {
    const size_t bad[2] = {3, 2};
    CHECK_STATUS(datamunge_stats_kruskal_wallis_test(v, 6, bad, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "kruskal_wallis_test: group sizes must sum to observations");
  }
  {
    const double tied[4] = {1, 1, 1, 1};
    const size_t two[2] = {2, 2};
    CHECK_STATUS(datamunge_stats_welch_anova(tied, 4, two, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "welch_anova: each group needs positive finite variance");
    CHECK_STATUS(datamunge_stats_dunn_test(tied, 4, two, 2, DATAMUNGE_STATS_P_ADJUST_HOLM, &dunn, &m),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "dunn_test: all observations are tied");
    CHECK_STATUS(datamunge_stats_kruskal_wallis_test(tied, 4, two, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "kruskal_wallis_test: all values are tied");
  }
  CHECK_STATUS(datamunge_stats_games_howell(v, 6, sizes, 2, 1.5, &gh, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: require 0 < conf_level < 1");
  return check_finish();
}
