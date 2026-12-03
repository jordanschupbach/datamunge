/** @file survival_tests_test.c
 *  @brief C tests of the weighted log-rank test (stats/survival_tests.h). */
#include "../check.h"

#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/survival_tests.h>

int main(void) {
  const datamunge_stats_SurvivalObservation obs[8] = {{1, true}, {3, true}, {4, false}, {6, true},
                                                      {2, true}, {5, true}, {8, true}, {9, false}};
  const int groups[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  datamunge_stats_SurvivalGroupTest t;
  datamunge_stats_SurvivalGroupTestOptions o = {0, 0, NULL, 0};
  size_t a;

  CHECK_OK(datamunge_stats_survival_group_test(obs, 8, groups, 8, NULL, &t));
  CHECK(t.n_groups == 2 && t.groups[0] == 0 && t.groups[1] == 1);
  CHECK_NEAR(t.chi_square, 0.846, 5e-4);
  CHECK(t.degrees_of_freedom == 1);
  /* Observed and expected totals agree; covariance rows sum to zero. */
  CHECK_NEAR(t.observed[0] + t.observed[1], 6, 1e-12);
  CHECK_NEAR(t.expected[0] + t.expected[1], 6, 1e-12);
  for (a = 0; a < 2; ++a) CHECK_NEAR(t.variance[a * 2] + t.variance[a * 2 + 1], 0, 1e-12);
  CHECK_NEAR(t.p_value, datamunge_stats_detail_chi_squared_test_survival(t.chi_square, 1), 0);
  datamunge_stats_SurvivalGroupTest_clear(&t);
  CHECK(t.groups == NULL && t.n_groups == 0);

  /* Peto-Peto weights with one stratum per pair of records still run. */
  {
    const int strata[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    o.rho = 1;
    o.strata = strata;
    o.n_strata = 8;
    CHECK_OK(datamunge_stats_survival_group_test(obs, 8, groups, 8, &o, &t));
    CHECK(t.p_value >= 0 && t.p_value <= 1);
    datamunge_stats_SurvivalGroupTest_clear(&t);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_stats_survival_group_test(obs, 8, groups, 7, NULL, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survival_group_test: need one group (and stratum) per observation");
  o.rho = -1;
  o.n_strata = 0;
  CHECK_STATUS(datamunge_stats_survival_group_test(obs, 8, groups, 8, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survival_group_test: weight exponents must be finite and nonnegative");
  {
    const int same[8] = {0};
    CHECK_STATUS(datamunge_stats_survival_group_test(obs, 8, same, 8, NULL, &t), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "survival_group_test: need at least two groups");
  }
  {
    const datamunge_stats_SurvivalObservation bad[2] = {{1, true}, {NAN, true}};
    CHECK_STATUS(datamunge_stats_survival_group_test(bad, 2, groups + 3, 2, NULL, &t), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "survival_group_test: times must be finite and nonnegative");
  }
  return check_finish();
}
