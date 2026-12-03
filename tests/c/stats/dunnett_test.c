/** @file dunnett_test.c
 *  @brief C tests of Dunnett's many-to-one comparisons. */
#include "../check.h"

#include <datamunge/stats/dunnett.h>

#include <math.h>

int main(void) {
  const double control[] = {1, 2, 3};
  const double treated[] = {4, 5, 6};
  const double same[] = {1, 2, 3};
  const double bad[] = {1, NAN};
  const double* groups[] = {control, treated, same};
  const double* bad_groups[] = {control, bad};
  const size_t sizes[] = {3, 3, 3};
  datamunge_stats_DunnettOptions o = datamunge_stats_DunnettOptions_default();
  datamunge_stats_DunnettComparison c[2];
  datamunge_stats_DunnettResult r;

  CHECK(o.control == 0 && o.conf_level == .95 && o.integration.abs_tol == 1e-5);
  CHECK(o.integration.max_points == 2000000 && o.integration.shifts == 12 && o.integration.seed == 1);
  o.integration.abs_tol = 1e-3;
  o.integration.max_points = 20000;
  CHECK_OK(datamunge_stats_dunnett_test(groups, sizes, 3, &o, c, &r));
  CHECK_NEAR(r.df, 6.0, 0);
  CHECK_NEAR(r.pooled_sd, 1.0, 1e-15);
  CHECK(c[0].treatment == 1 && c[1].treatment == 2);
  CHECK_NEAR(c[0].estimate, 3.0, 1e-15);
  CHECK_NEAR(c[0].std_error, sqrt(2.0 / 3.0), 1e-15);
  CHECK_NEAR(c[0].statistic, 3.0 / sqrt(2.0 / 3.0), 1e-12);
  CHECK(c[0].p_value < 0.05);
  CHECK_NEAR(c[1].p_value, 1.0, 1e-12);
  CHECK(r.critical_value > 2.447 && r.critical_value < 2.97);
  CHECK_NEAR(c[0].conf_high - c[0].conf_low, 2 * r.critical_value * c[0].std_error, 1e-12);
  CHECK(r.integration_error >= 0);

  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  CHECK_OK(datamunge_stats_dunnett_test(groups, sizes, 3, &o, c, &r));
  CHECK(isinf(c[0].conf_high) && c[0].conf_high > 0);

  CHECK_STATUS(datamunge_stats_dunnett_test(groups, sizes, 1, &o, c, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dunnett_test: need at least two groups and a valid control index");
  o.conf_level = 1.0;
  CHECK_STATUS(datamunge_stats_dunnett_test(groups, sizes, 3, &o, c, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dunnett_test: conf_level must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_dunnett_test(bad_groups, sizes, 2, NULL, c, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dunnett_test: every group must be nonempty and finite");
  return check_finish();
}
