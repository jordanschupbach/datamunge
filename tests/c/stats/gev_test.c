/** @file gev_test.c
 *  @brief C tests of the GEV API (datamunge/stats/gev.h).
 */
#include <datamunge/stats/gev.h>

#include "../check.h"

int main(void) {
  double v = 0;
  CHECK_OK(datamunge_stats_gev_cdf(0, 0, 1, 0, &v));
  CHECK_NEAR(v, exp(-1.0), 1e-15);
  CHECK_OK(datamunge_stats_gev_cdf(-3, 0, 1, 0.5, &v)); /* below the support of xi > 0 */
  CHECK(v == 0.0);
  CHECK_OK(datamunge_stats_gev_cdf(3, 0, 1, -0.5, &v)); /* above the support of xi < 0 */
  CHECK(v == 1.0);
  double q = 0;
  CHECK_OK(datamunge_stats_gev_quantile(0.3, 1, 2, 0.2, &q));
  CHECK_OK(datamunge_stats_gev_cdf(q, 1, 2, 0.2, &v));
  CHECK_NEAR(v, 0.3, 1e-12);
  CHECK_OK(datamunge_stats_gev_quantile(exp(-1.0), 0, 1, 0, &q)); /* Gumbel: -log(-log p) */
  CHECK_NEAR(q, 0.0, 1e-15);
  CHECK_OK(datamunge_stats_gev_log_density(0, 0, 1, 0, &v));
  CHECK_NEAR(v, -1.0, 1e-15);
  CHECK_STATUS(datamunge_stats_gev_cdf(0, 0, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gev_cdf: scale must be positive");
  CHECK_STATUS(datamunge_stats_gev_quantile(1, 0, 1, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gev_quantile: need p in (0, 1) and scale > 0");

  const double x[] = {3.1, 2.4, 4.0, 2.9, 3.3, 5.2, 2.7, 3.6, 3.0, 4.4};
  datamunge_stats_GevOptions o = datamunge_stats_GevOptions_default();
  o.gumbel = true;
  datamunge_stats_GevFit fit;
  CHECK_OK(datamunge_stats_fit_gev(x, 10, &o, &fit));
  CHECK_NEAR(fit.location, 3.09, 0.005);
  CHECK(fit.converged && fit.gumbel && fit.shape == 0 && fit.covariance_size == 2 && isnan(fit.shape_se));
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 4, 1e-12);
  CHECK_NEAR(fit.covariance[1], fit.covariance[2], 1e-9);

  o = datamunge_stats_GevOptions_default();
  o.method = DATAMUNGE_STATS_GEV_L_MOMENTS;
  CHECK_OK(datamunge_stats_fit_gev(x, 10, &o, &fit));
  CHECK(fit.covariance_size == 0 && isnan(fit.location_se) && fit.converged);

  datamunge_stats_GevFit ml;
  CHECK_OK(datamunge_stats_fit_gev(x, 10, NULL, &ml));
  CHECK(ml.covariance_size == 3 && ml.log_likelihood >= fit.log_likelihood);

  datamunge_stats_GumbelTest t;
  CHECK_OK(datamunge_stats_gumbel_test(x, 10, &t));
  CHECK(t.statistic >= 0 && t.p_value > 0 && t.p_value <= 1);
  CHECK(t.gev.log_likelihood == ml.log_likelihood);

  datamunge_stats_GevReturnLevel r;
  CHECK_OK(datamunge_stats_gev_return_level(ml.location, ml.scale, ml.shape, ml.log_likelihood,
                                            datamunge_cmat_f64_of(ml.covariance, 3, 3), x, 10, 10, 0.95, &r));
  CHECK_OK(datamunge_stats_gev_quantile(0.9, ml.location, ml.scale, ml.shape, &q));
  CHECK_NEAR(r.level, q, 1e-9);
  CHECK(r.wald_lower < r.level && r.level < r.wald_upper);
  CHECK(isnan(r.profile_lower) || r.profile_lower < r.level);

  CHECK_STATUS(datamunge_stats_gev_return_level(0, 1, 0, 0, datamunge_cmat_f64_of(NULL, 0, 0), x, 10, 10, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gev_return_level: needs a maximum-likelihood fit with a covariance");
  CHECK_STATUS(datamunge_stats_fit_gev(x, 2, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_gev: need at least 3 maxima");
  const double same[] = {1, 1, 1};
  CHECK_STATUS(datamunge_stats_fit_gev(same, 3, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_gev: maxima must not all be equal");
  return check_finish();
}
