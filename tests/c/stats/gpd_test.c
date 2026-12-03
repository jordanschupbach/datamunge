/** @file gpd_test.c
 *  @brief C tests of the GPD API (datamunge/stats/gpd.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/gpd.h>

#include "../check.h"

int main(void) {
  double v = 0, q = 0;
  CHECK_OK(datamunge_stats_gpd_cdf(1, 1, 0, &v)); /* exponential */
  CHECK_NEAR(v, 1 - exp(-1.0), 1e-15);
  CHECK_OK(datamunge_stats_gpd_cdf(-1, 1, 0.3, &v));
  CHECK(v == 0.0);
  CHECK_OK(datamunge_stats_gpd_cdf(5, 1, -0.5, &v)); /* beyond the upper end point 2 */
  CHECK(v == 1.0);
  CHECK_OK(datamunge_stats_gpd_quantile(0.7, 2, 0.25, &q));
  CHECK_OK(datamunge_stats_gpd_cdf(q, 2, 0.25, &v));
  CHECK_NEAR(v, 0.7, 1e-12);
  CHECK_OK(datamunge_stats_gpd_log_density(0, 2, 0.1, &v));
  CHECK_NEAR(v, -log(2.0), 1e-15);
  CHECK_OK(datamunge_stats_gpd_log_density(-1, 2, 0.1, &v));
  CHECK(isinf(v) && v < 0);
  CHECK_STATUS(datamunge_stats_gpd_quantile(1, 1, 0, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gpd_quantile: need p in [0, 1) and scale > 0");

  double data[200];
  for (int i = 0; i < 200; ++i) {
    const double u = (i + 0.5) / 200.0;
    CHECK_OK(datamunge_stats_gpd_quantile(u, 1.5, 0.2, &data[i]));
    data[i] += 1.0; /* threshold 1 */
  }
  datamunge_stats_GpdFit fit;
  CHECK_OK(datamunge_stats_fit_gpd(data, 200, 1.0, NULL, &fit));
  CHECK(fit.iterations > 0);
  CHECK(fit.covariance_size == 2);
  CHECK(fit.exceedances == 200);
  CHECK_NEAR(fit.scale, 1.5, 0.3);
  CHECK_NEAR(fit.shape, 0.2, 0.15);
  CHECK_NEAR(fit.covariance[1], fit.covariance[2], 1e-9);
  datamunge_stats_GpdOptions o = datamunge_stats_GpdOptions_default();
  o.tolerance = 1e-4;
  datamunge_stats_GpdFit loose;
  CHECK_OK(datamunge_stats_fit_gpd(data, 200, 1.0, &o, &loose));
  CHECK(loose.converged && loose.iterations < 200);
  CHECK_NEAR(loose.shape, fit.shape, 1e-3);
  o.exponential = true;
  datamunge_stats_GpdFit e;
  CHECK_OK(datamunge_stats_fit_gpd(data, 200, 1.0, &o, &e));
  CHECK(e.shape == 0 && e.covariance_size == 1 && isnan(e.shape_se) && e.log_likelihood <= fit.log_likelihood);

  datamunge_stats_GpdReturnLevel r;
  CHECK_OK(datamunge_stats_gpd_return_level(&fit, data, 200, 10, 100, 0.95, 1.0, &r));
  CHECK(r.observations == 1000 && r.wald_lower < r.level && r.level < r.wald_upper);
  CHECK(isnan(r.profile_upper) || r.profile_upper > r.level);
  CHECK_STATUS(datamunge_stats_gpd_return_level(&fit, data, 200, 0.001, 1, 0.95, 1.0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gpd_return_level: period too short (m * zeta * theta must exceed 1)");
  CHECK_STATUS(datamunge_stats_gpd_return_level(&fit, data, 200, 10, 100, 0.95, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gpd_return_level: extremal_index must be in (0, 1]");

  const double thresholds[] = {1.0, 2.0, 1e9};
  datamunge_stats_ThresholdDiagnostic* d = NULL;
  size_t nd = 0;
  CHECK_OK(datamunge_stats_threshold_diagnostics(data, 200, thresholds, 3, 0.95, &d, &nd));
  CHECK(nd == 2 && d[0].exceedances == 200 && d[0].shape == fit.shape);
  CHECK(d[0].mean_excess_lower < d[0].mean_excess && d[0].mean_excess < d[0].mean_excess_upper);
  datamunge_free(d);
  CHECK_STATUS(datamunge_stats_fit_gpd(data, 200, 1e9, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_gpd: need at least 3 exceedances");
  CHECK_STATUS(datamunge_stats_fit_gpd(data, 200, NAN, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_gpd: data and threshold must be finite");
  return check_finish();
}
