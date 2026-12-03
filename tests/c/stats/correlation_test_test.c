/** @file correlation_test_test.c
 *  @brief C tests for stats/correlation_test.h (closed forms, invariants, error messages). */
#include "../check.h"

#include <datamunge/stats/correlation_test.h>

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_KendallTau           k;
  const double x[5] = {1, 2, 3, 4, 5}, y[5] = {2, 4, 6, 8, 10}, z[5] = {5, 3, 4, 1, 2}, c[5] = {1, 1, 1, 1, 1};
  const double tx[4] = {1, 1, 2, 3}, ty[4] = {1, 2, 2, 3};

  CHECK_OK(datamunge_stats_pearson_correlation_test(x, 5, y, 5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK(r.estimate1 == 1.0 && r.parameter1 == 3 && r.has_conf_int);
  CHECK_STR(r.method, "Pearson's product-moment correlation");
  CHECK_OK(datamunge_stats_pearson_correlation_test(x, 5, z, 5, DATAMUNGE_STATS_ALTERNATIVE_LESS, 0.9, &r));
  CHECK_NEAR(r.estimate1, -0.8, 1e-15);
  CHECK(r.conf_int_lower == -1.0 && r.conf_int_upper > r.estimate1);
  CHECK_NEAR(r.statistic, -0.8 * sqrt(3.0 / 0.36), 1e-12);

  CHECK_OK(datamunge_stats_spearman_correlation_test(x, 5, z, 5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.estimate1, -0.8, 1e-15);
  CHECK(!r.has_conf_int);
  CHECK_STR(r.method, "Spearman's rank correlation rho");

  CHECK_STATUS(datamunge_stats_pearson_correlation_test(x, 5, c, 5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "correlation_test: constant sample");
  CHECK_STATUS(datamunge_stats_pearson_correlation_test(x, 2, y, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pearson_correlation_test: x and y must have equal length >= 3");
  CHECK_STATUS(datamunge_stats_spearman_correlation_test(x, 5, y, 4, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spearman_correlation_test: x and y must have equal length >= 3");

  CHECK_OK(datamunge_stats_kendall_tau(x, 5, z, 5, &k));
  CHECK(k.concordant == 2 && k.discordant == 8 && k.ties_x == 0);
  CHECK_NEAR(k.tau_a, -0.6, 1e-15);
  CHECK_NEAR(k.tau_b, -0.6, 1e-15);
  CHECK_OK(datamunge_stats_kendall_tau(tx, 4, ty, 4, &k));
  CHECK(k.ties_x == 1 && k.ties_y == 1 && k.ties_xy == 0 && k.concordant == 4 && k.discordant == 0);
  CHECK_NEAR(k.tau_b, 4.0 / 5.0, 1e-15);
  CHECK_OK(datamunge_stats_kendall_tau(c, 5, x, 5, &k));
  CHECK(k.ties_x == 10 && k.tau_b == 0.0);
  CHECK_STATUS(datamunge_stats_kendall_tau(x, 1, y, 1, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kendall_tau: need two equal-length vectors of length >= 2");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
