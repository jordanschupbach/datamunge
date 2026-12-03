/** @file rmst_test.c
 *  @brief C tests of restricted mean survival time (stats/rmst.h). */
#include "../check.h"

#include <datamunge/stats/rmst.h>

int main(void) {
  const datamunge_stats_SurvivalObservation obs[6] = {{1, true}, {2, true}, {3, false},
                                                      {2, true}, {4, true}, {5, false}};
  const int groups[6] = {0, 0, 0, 1, 1, 1};
  const int three[6] = {0, 0, 1, 1, 2, 2};
  datamunge_stats_RmstEstimate e;
  datamunge_stats_RmstComparison c;

  /* KM 1 -> 2/3 -> 1/3: area 1 + 2/3 + 1/3 = 2 up to tau = 3. */
  CHECK_OK(datamunge_stats_rmst(obs, 3, 3, 0.95, &e));
  CHECK_NEAR(e.rmst, 2.0, 1e-15);
  CHECK_NEAR(e.rmtl, 1.0, 1e-15);
  CHECK(e.standard_error > 0 && e.lower < e.rmst && e.upper > e.rmst);
  /* No events before tau: area is tau and the variance is zero. */
  CHECK_OK(datamunge_stats_rmst(obs + 2, 1, 3, 0.95, &e));
  CHECK_NEAR(e.rmst, 3.0, 0);
  CHECK(e.standard_error == 0);

  CHECK_OK(datamunge_stats_rmst_compare(obs, 6, groups, 6, 3, 0.95, &c));
  CHECK(c.groups[0] == 0 && c.groups[1] == 1);
  CHECK_NEAR(c.difference.estimate, 2.0 / 3, 1e-12);
  CHECK_NEAR(c.ratio.estimate, c.arms[1].rmst / c.arms[0].rmst, 1e-12);
  CHECK(c.difference.p_value > 0 && c.difference.p_value <= 1);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_rmst(obs, 0, 1, 0.95, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst: no observations");
  CHECK_STATUS(datamunge_stats_rmst(obs, 3, 4, 0.95, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst: tau must be positive and at most the largest observed time");
  CHECK_STATUS(datamunge_stats_rmst(obs, 3, 2, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst: confidence must be in (0, 1)");
  {
    const datamunge_stats_SurvivalObservation bad[1] = {{-2, true}};
    CHECK_STATUS(datamunge_stats_rmst(bad, 1, 1, 0.95, &e), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "rmst: times must be finite and nonnegative");
  }
  CHECK_STATUS(datamunge_stats_rmst_compare(obs, 6, groups, 5, 3, 0.95, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst_compare: need one group per observation");
  CHECK_STATUS(datamunge_stats_rmst_compare(obs, 6, three, 6, 3, 0.95, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst_compare: need exactly two groups");
  CHECK_STATUS(datamunge_stats_rmst_compare(obs, 6, groups, 6, 4.5, 0.95, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rmst: tau must be positive and at most the largest observed time");
  return check_finish();
}
