/* C tests for datamunge/stats/group_sequential.h. */
#include <datamunge/stats/group_sequential.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_AlphaSpending s = {DATAMUNGE_STATS_SPENDING_OBRIEN_FLEMING, .025, 1};
  double a = -1;
  CHECK_OK(datamunge_stats_alpha_spent(1.0, &s, &a));
  CHECK_NEAR(a, .025, 1e-12);
  CHECK_OK(datamunge_stats_alpha_spent(0.0, &s, &a));
  CHECK(a == 0);
  CHECK_OK(datamunge_stats_alpha_spent(2.0, &s, &a));
  CHECK_NEAR(a, .025, 1e-12);
  s.function = DATAMUNGE_STATS_SPENDING_POWER;
  s.parameter = 2;
  CHECK_OK(datamunge_stats_alpha_spent(.5, &s, &a));
  CHECK_NEAR(a, .025 * .25, 1e-17);
  s.function = DATAMUNGE_STATS_SPENDING_POCOCK;
  CHECK_OK(datamunge_stats_alpha_spent(1.0, &s, &a));
  CHECK_NEAR(a, .025, 1e-15);
  s.function = DATAMUNGE_STATS_SPENDING_HWANG_SHIH_DECANI;
  s.parameter = 0;
  CHECK_OK(datamunge_stats_alpha_spent(.4, &s, &a));
  CHECK_NEAR(a, .01, 1e-17);
  CHECK_STATUS(datamunge_stats_alpha_spent(-1, &s, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alpha_spent: t must be finite and nonnegative");
  s.function = DATAMUNGE_STATS_SPENDING_POWER;
  s.parameter = 0;
  CHECK_STATUS(datamunge_stats_alpha_spent(.5, &s, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alpha_spent: power family needs rho > 0");

  /* One look: the fixed-sample critical value. */
  s.function = DATAMUNGE_STATS_SPENDING_OBRIEN_FLEMING;
  const double one[] = {1.0};
  double z[3], nom[3], cum[3];
  CHECK_OK(datamunge_stats_group_sequential_boundaries(one, 1, &s, z, nom, cum));
  CHECK_NEAR(z[0], 1.959963984540054, 1e-9);
  CHECK_NEAR(nom[0], .025, 1e-12);
  /* Three equally spaced O'Brien–Fleming looks: decreasing boundaries, total alpha spent. */
  const double t3[] = {1.0 / 3, 2.0 / 3, 1.0};
  CHECK_OK(datamunge_stats_group_sequential_boundaries(t3, 3, &s, z, nom, cum));
  CHECK(z[0] > z[1] && z[1] > z[2] && z[2] > 1.96);
  CHECK_NEAR(cum[2], .025, 1e-12);
  /* The crossing probability under the null is the spent alpha. */
  double stage[3], running[3], total = 0, expected = 0;
  CHECK_OK(datamunge_stats_boundary_crossing_probabilities(t3, 3, z, 3, 0.0, stage, running, &total, &expected));
  CHECK_NEAR(total, .025, 1e-6);
  CHECK_NEAR(running[0], cum[0], 1e-6);
  CHECK(expected > 0.9 && expected <= 1.0);
  double drift = 0;
  CHECK_OK(datamunge_stats_drift_for_power(t3, 3, z, 3, .9, &drift));
  CHECK_OK(datamunge_stats_boundary_crossing_probabilities(t3, 3, z, 3, drift, NULL, NULL, &total, NULL));
  CHECK_NEAR(total, .9, 1e-9);
  /* Futility design. */
  datamunge_stats_AlphaSpending beta = {DATAMUNGE_STATS_SPENDING_HWANG_SHIH_DECANI, .1, -2};
  double eff[3], fut[3], ca[3], cb[3];
  datamunge_stats_FutilityDesign d;
  CHECK_OK(datamunge_stats_group_sequential_futility(t3, 3, &s, &beta, eff, fut, ca, cb, &d));
  CHECK(eff[0] == z[0] && eff[2] == z[2]);
  CHECK(fut[0] < eff[0] && fut[2] == eff[2]);
  CHECK_NEAR(cb[2], .1, 1e-6);
  CHECK(d.drift > d.fixed_drift && d.inflation > 1);
  CHECK_NEAR(d.inflation, (d.drift / d.fixed_drift) * (d.drift / d.fixed_drift), 1e-15);
  /* Errors. */
  const double bad[] = {.5, .4};
  CHECK_STATUS(datamunge_stats_group_sequential_boundaries(bad, 2, &s, z, nom, cum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "group sequential: fractions must increase strictly within (0, 1]");
  CHECK_STATUS(datamunge_stats_group_sequential_boundaries(bad, 0, &s, z, nom, cum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "group sequential: need at least one look");
  CHECK_STATUS(datamunge_stats_boundary_crossing_probabilities(t3, 3, z, 2, 0.0, stage, running, &total, &expected),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "boundary_crossing_probabilities: need one boundary per look");
  CHECK_STATUS(datamunge_stats_drift_for_power(t3, 3, z, 3, .01, &drift), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "drift_for_power: power must lie between the size and 1");
  const double t2[] = {.5, .9};
  CHECK_STATUS(datamunge_stats_group_sequential_futility(t2, 2, &s, &beta, eff, fut, ca, cb, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "group_sequential_futility: the last fraction must be 1");
  return check_finish();
}
