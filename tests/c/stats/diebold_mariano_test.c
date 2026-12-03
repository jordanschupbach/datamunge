/* C tests for datamunge/stats/diebold_mariano.h. */
#include <datamunge/stats/diebold_mariano.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_DieboldMarianoOptions o = {1, 2.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED,
                                             DATAMUNGE_STATS_DM_VARIANCE_ACF};
  datamunge_stats_DieboldMarianoTest t;
  const double d[] = {.5, .2, .9, .4, .1, .7, .3, .6};
  CHECK_OK(datamunge_stats_diebold_mariano_test_differentials(d, 8, &o, &t));
  CHECK_NEAR(t.mean_differential, 0.4625, 1e-15);
  /* h = 1: V = gamma0 / n, k = sqrt((n - 1) / n). */
  double g0 = 0;
  for (int i = 0; i < 8; ++i) g0 += (d[i] - 0.4625) * (d[i] - 0.4625);
  g0 /= 8;
  CHECK_NEAR(t.variance, g0 / 8, 1e-15);
  CHECK_NEAR(t.correction, sqrt(7.0 / 8.0), 1e-15);
  CHECK_NEAR(t.statistic, t.correction * 0.4625 / sqrt(t.variance), 1e-12);
  CHECK(t.horizon_used == 1 && t.observations == 8);
  CHECK(t.p_value > 0 && t.p_value < 1);
  /* One-sided p-values add up. */
  datamunge_stats_DieboldMarianoTest lo, hi;
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_LESS;
  CHECK_OK(datamunge_stats_diebold_mariano_test_differentials(d, 8, &o, &lo));
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  CHECK_OK(datamunge_stats_diebold_mariano_test_differentials(d, 8, &o, &hi));
  CHECK_NEAR(lo.p_value + hi.p_value, 1.0, 1e-12);
  CHECK_NEAR(2 * hi.p_value, t.p_value, 1e-15);

  /* Equal errors give zero differentials: zero variance. */
  const double e[] = {1, -2, 3, -4};
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  CHECK_STATUS(datamunge_stats_diebold_mariano_test(e, 4, e, 4, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: variance of the loss differential is zero");
  /* Loss |e|^p: swapping the series flips the sign. */
  const double f[] = {0.5, 1, -1, 2};
  datamunge_stats_DieboldMarianoTest a, b;
  CHECK_OK(datamunge_stats_diebold_mariano_test(e, 4, f, 4, &o, &a));
  CHECK_OK(datamunge_stats_diebold_mariano_test(f, 4, e, 4, &o, &b));
  CHECK(a.statistic == -b.statistic && a.p_value == b.p_value);

  CHECK_STATUS(datamunge_stats_diebold_mariano_test(e, 4, f, 3, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: error series must have equal length");
  o.power = 0;
  CHECK_STATUS(datamunge_stats_diebold_mariano_test(e, 4, f, 4, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: loss power must be positive");
  o.power = 2;
  CHECK_STATUS(datamunge_stats_diebold_mariano_test_differentials(d, 2, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: need at least three forecast errors");
  o.horizon = 9;
  CHECK_STATUS(datamunge_stats_diebold_mariano_test_differentials(d, 8, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: horizon must be between 1 and the number of errors");
  const double bad[] = {1, NAN, 2};
  o.horizon = 1;
  CHECK_STATUS(datamunge_stats_diebold_mariano_test_differentials(bad, 3, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diebold_mariano_test: values must be finite");
  /* Bartlett weights keep the variance positive for h > 1. */
  o.horizon = 3;
  o.variance = DATAMUNGE_STATS_DM_VARIANCE_BARTLETT;
  CHECK_OK(datamunge_stats_diebold_mariano_test_differentials(d, 8, &o, &t));
  CHECK(t.variance > 0 && t.horizon_used == 3);
  return check_finish();
}
