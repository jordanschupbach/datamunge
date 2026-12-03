/** @file robust_summary_test.c
 *  @brief C tests of quantiles, ECDF bands and robust summaries. */
#include "../check.h"

#include <datamunge/stats/robust_summary.h>

#include <math.h>

int main(void) {
  const double x[] = {3, 1, 4, 1, 5, 9, 2, 6};
  const double p[] = {0, 0.25, 0.5, 1};
  const double w[] = {1, 1, 1, 1, 1, 1, 1, 0};
  const double bad_p[] = {1.5};
  double q[4], v = 0, weights[8];
  size_t wc = 0;
  datamunge_stats_ExactQuantileInterval e;
  datamunge_stats_EmpiricalCdfBand band = {0};
  datamunge_stats_EmpiricalCdfPoint pt;
  datamunge_stats_TrimmedSummary t;
  datamunge_stats_HuberLocationScale h;
  datamunge_stats_EmpiricalLikelihoodMeanTest el;
  datamunge_stats_EmpiricalLikelihoodMeanInterval ei;

  CHECK_OK(datamunge_stats_sample_quantiles(x, 8, p, 4, 7, q));
  CHECK_NEAR(q[0], 1, 0);
  CHECK_NEAR(q[1], 1.75, 1e-15);
  CHECK_NEAR(q[2], 3.5, 1e-15);
  CHECK_NEAR(q[3], 9, 0);
  CHECK_STATUS(datamunge_stats_sample_quantiles(x, 8, p, 4, 10, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sample_quantiles: type must be in [1, 9]");
  CHECK_STATUS(datamunge_stats_sample_quantiles(x, 8, bad_p, 1, 7, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quantile: probability must be in [0, 1]");

  CHECK_OK(datamunge_stats_weighted_empirical_quantiles(x, 8, w, 8, p, 4, q));
  CHECK_NEAR(q[2], 3, 0);
  CHECK_NEAR(q[3], 9, 0);
  CHECK_STATUS(datamunge_stats_weighted_empirical_quantiles(x, 8, w, 7, p, 4, q), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_stats_harrell_davis_quantiles(x, 8, p + 2, 1, q));
  CHECK(q[0] > 3 && q[0] < 4.5);

  CHECK_OK(datamunge_stats_exact_quantile_interval(x, 8, 0.5, 0.9, &e));
  CHECK(e.lower_rank == 2 && e.upper_rank == 7);
  CHECK_NEAR(e.lower, 1, 0);
  CHECK_NEAR(e.upper, 6, 0);
  CHECK(e.coverage >= 0.9);

  CHECK_OK(datamunge_stats_EmpiricalCdfBand_build(x, 8, 0.95, &band));
  CHECK(band.count == 7);
  CHECK_NEAR(band.knots[0].cdf, 0.25, 0);
  CHECK_OK(datamunge_stats_EmpiricalCdfBand_evaluate(&band, 4.5, &pt));
  CHECK_NEAR(pt.cdf, 0.625, 0);
  CHECK_NEAR(pt.upper, fmin(1, 0.625 + band.half_width), 0);
  CHECK_STATUS(datamunge_stats_EmpiricalCdfBand_evaluate(&band, NAN, &pt), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_EmpiricalCdfBand_clear(&band);
  CHECK(band.knots == NULL);

  CHECK_OK(datamunge_stats_median_absolute_deviation(x, 8, NULL, 1, &v));
  CHECK_NEAR(v, 2, 1e-15);
  CHECK_OK(datamunge_stats_trimmed_summary(x, 8, 0.125, &t));
  CHECK_NEAR(t.trimmed_mean, 21.0 / 6, 1e-15);
  CHECK_STATUS(datamunge_stats_trimmed_summary(x, 8, 0.5, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trimmed_summary: fraction must be in [0, 0.5)");

  CHECK_OK(datamunge_stats_huber_location_scale(x, 8, 1.5, 1e-8, 200, &h));
  CHECK(h.converged && h.location > 2.5 && h.location < 4.5 && h.scale > 0);
  CHECK_OK(datamunge_stats_qn_scale(x, 8, 1, &v));
  CHECK(v > 0);
  CHECK_OK(datamunge_stats_sn_scale(x, 8, 1, &v));
  CHECK(v > 0);

  CHECK_OK(datamunge_stats_empirical_likelihood_mean_test(x, 8, 3.875, &el, weights, &wc));
  CHECK_NEAR(el.statistic, 0, 1e-12);
  CHECK(wc == 8);
  CHECK_NEAR(weights[0], 0.125, 1e-12);
  CHECK_OK(datamunge_stats_empirical_likelihood_mean_test(x, 8, 9, &el, NULL, &wc));
  CHECK(isinf(el.statistic) && wc == 0);
  CHECK_OK(datamunge_stats_empirical_likelihood_mean_interval(x, 8, 0.95, &ei));
  CHECK(ei.lower < 3.875 && 3.875 < ei.upper);
  CHECK_NEAR(ei.cutoff, 3.841458820694124, 1e-9);
  CHECK_STATUS(datamunge_stats_empirical_likelihood_mean_test(x, 8, INFINITY, &el, NULL, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical likelihood: null mean must be finite");
  return check_finish();
}
