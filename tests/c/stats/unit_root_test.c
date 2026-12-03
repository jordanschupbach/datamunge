/* C tests for datamunge/stats/unit_root.h. */
#include <datamunge/stats/unit_root.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* MacKinnon (2010) asymptotic 5% value with a constant: -2.86154 + O(1/n). */
  datamunge_stats_UnitRootCriticalValues cv;
  CHECK_OK(datamunge_stats_unit_root_critical_values(DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT, 1000000000, &cv));
  CHECK_NEAR(cv.five_percent, -2.86154, 1e-8);
  CHECK(cv.one_percent < cv.five_percent && cv.five_percent < cv.ten_percent);
  CHECK_STATUS(datamunge_stats_unit_root_critical_values(DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE, 0, &cv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unit_root_critical_values: need a positive sample size");

  /* p-values: monotone, bounded, NaN in -> NaN out. */
  CHECK(datamunge_stats_unit_root_p_value(-30, DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT) == 0);
  CHECK(datamunge_stats_unit_root_p_value(5, DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT) == 1);
  CHECK(isnan(datamunge_stats_unit_root_p_value(NAN, DATAMUNGE_STATS_UNIT_ROOT_TREND_LINEAR)));
  CHECK_NEAR(datamunge_stats_unit_root_p_value(-2.86154, DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT), 0.05, 0.005);
  CHECK(datamunge_stats_unit_root_p_value(-3, DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT) <
        datamunge_stats_unit_root_p_value(-2, DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT));

  /* A strongly mean-reverting series rejects a unit root; KPSS accepts stationarity. */
  double y[200];
  unsigned s = 12345;
  double prev = 0;
  for (int t = 0; t < 200; ++t) {
    s = s * 1103515245u + 12345u;
    const double e = ((double)(s >> 8) / 16777216.0) - 0.5;
    prev = 0.2 * prev + e;
    y[t] = prev;
  }
  datamunge_stats_AdfOptions adf = {DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT, DATAMUNGE_STATS_LAG_SELECTION_AIC, false, 0};
  datamunge_stats_UnitRootTest r;
  CHECK_OK(datamunge_stats_augmented_dickey_fuller(y, 200, &adf, &r));
  CHECK(r.p_value < 0.01 && r.statistic < r.critical.one_percent);
  CHECK(isnan(r.z_alpha));
  CHECK(r.observations == 199 - r.lags);
  datamunge_stats_PhillipsPerronOptions pp = {DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT, false, 0};
  CHECK_OK(datamunge_stats_phillips_perron(y, 200, &pp, &r));
  CHECK(r.p_value < 0.01 && r.lags == 4 && r.observations == 199);
  datamunge_stats_KpssOptions kp = {DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT, false, 0};
  datamunge_stats_KpssTest k;
  CHECK_OK(datamunge_stats_kpss_test(y, 200, &kp, &k));
  CHECK(k.p_value == 0.10 && k.p_value_truncated);

  /* A random walk with an AR(1) innovation-free drift: KPSS rejects. */
  double w[200];
  prev = 0;
  for (int t = 0; t < 200; ++t) {
    s = s * 1103515245u + 12345u;
    prev += ((double)(s >> 8) / 16777216.0) - 0.4;
    w[t] = prev;
  }
  CHECK_OK(datamunge_stats_kpss_test(w, 200, &kp, &k));
  CHECK(k.p_value == 0.01);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_augmented_dickey_fuller(y, 3, &adf, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unit root test: need at least four finite observations");
  const double flat[6] = {2, 2, 2, 2, 2, 2};
  CHECK_STATUS(datamunge_stats_phillips_perron(flat, 6, &pp, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unit root test: singular regression (constant series?)");
  kp.trend = DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE;
  CHECK_STATUS(datamunge_stats_kpss_test(y, 200, &kp, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kpss_test: trend must be constant or linear");
  adf.has_lags = true;
  adf.lags = 50;
  adf.selection = DATAMUNGE_STATS_LAG_SELECTION_FIXED;
  CHECK_STATUS(datamunge_stats_augmented_dickey_fuller(y, 20, &adf, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "augmented_dickey_fuller: series too short for the lags");
  return check_finish();
}
