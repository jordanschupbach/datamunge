/** @file arellano_bond_test.c
 *  @brief The C Arellano-Bond estimator on a simulated AR(1) panel, plus validation errors. */
#include <datamunge/stats/arellano_bond.h>
#include <math.h>

#include "../check.h"

/** @brief Deterministic pseudo-normal noise (sum of uniforms from an LCG). */
static double noise(unsigned long long* s) {
  double t = 0;
  for (int i = 0; i < 12; ++i) {
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    t += (double)(*s >> 11) / 9007199254740992.0;
  }
  return t - 6;
}

int main(void) {
  enum { UNITS = 60, T = 8, N = UNITS * T };
  static double y[N];
  static int64_t unit[N], time[N];
  unsigned long long seed = 7;
  for (int i = 0; i < UNITS; ++i) {
    const double effect = noise(&seed);
    double prev = effect;
    for (int t = 0; t < T; ++t) {
      prev = 0.5 * prev + effect + noise(&seed);
      y[i * T + t] = prev;
      unit[i * T + t] = i;
      time[i * T + t] = 2000 + t;
    }
  }
  datamunge_cmat_f64 none = {NULL, N, 0, 0, 1};
  datamunge_stats_ArellanoBondOptions o = datamunge_stats_arellano_bond_defaults();
  CHECK(o.collapse == 1 && o.minimum_outcome_lag == 2 && o.max_serial_order == 2);
  datamunge_stats_ArellanoBondFit f;
  CHECK_OK(datamunge_stats_fit_arellano_bond(none, y, N, unit, N, time, N, &o, &f));
  CHECK(f.count == 1 && f.units == UNITS && f.equation_count == UNITS * (T - 2));
  CHECK(fabs(f.coefficients[0] - 0.5) < 0.25); /* consistent for the AR coefficient */
  CHECK(f.covariance[0] > 0);
  CHECK(f.serial_count == 2 && f.serial_correlation[0].lag == 1);
  CHECK(f.serial_correlation[0].statistic < 0); /* differenced errors are negatively correlated */
  CHECK(!f.has_hansen);
  CHECK(f.equation_rows[0] == 2);
  CHECK_NEAR(f.fitted[0] + f.residuals[0], y[2] - y[1], 1e-12);
  datamunge_stats_ArellanoBondFit_free(&f);

  o.step = DATAMUNGE_STATS_ARELLANO_BOND_STEP_TWO;
  CHECK_OK(datamunge_stats_fit_arellano_bond(none, y, N, unit, N, time, N, &o, &f));
  CHECK(f.has_hansen && f.hansen_df == f.instrument_rank - 1);
  CHECK(f.hansen_p_value >= 0 && f.hansen_p_value <= 1);
  datamunge_stats_ArellanoBondFit_free(&f);

  o.minimum_outcome_lag = 1;
  CHECK_STATUS(datamunge_stats_fit_arellano_bond(none, y, N, unit, N, time, N, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Arellano-Bond: invalid inputs or controls");
  o.minimum_outcome_lag = 2;
  time[1] = time[0];
  CHECK_STATUS(datamunge_stats_fit_arellano_bond(none, y, N, unit, N, time, N, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Arellano-Bond: duplicate period within a unit");
  return check_finish();
}
