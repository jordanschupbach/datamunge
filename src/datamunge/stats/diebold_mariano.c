/** @file diebold_mariano.c
 *  @brief Autocovariance-based long-run variance and the corrected t reference. */
#include <datamunge/stats/diebold_mariano.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>

/* Upper tail P(T > x) of t_df without cancellation. */
static datamunge_status upper_t(double x, double df, double* out) {
  double ib = 0;
  DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(.5 * df, .5, df / (df + x * x), &ib));
  const double half = .5 * ib;
  *out = x >= 0 ? half : 1 - half;
  return DATAMUNGE_OK;
}

static double dm_gamma(const double* d, size_t n, double mean, size_t lag) {
  double s = 0;
  for (size_t t = lag; t < n; ++t) s += (d[t] - mean) * (d[t - lag] - mean);
  return s / (double)n;
}

static double dm_long_run(const double* d, size_t n, double mean, size_t horizon, datamunge_stats_DmVariance kind) {
  double v = dm_gamma(d, n, mean, 0);
  for (size_t j = 1; j < horizon; ++j) {
    const double w = kind == DATAMUNGE_STATS_DM_VARIANCE_BARTLETT ? 1 - (double)j / (double)horizon : 1.0;
    v += 2 * w * dm_gamma(d, n, mean, j);
  }
  return v / (double)n;
}

datamunge_status datamunge_stats_diebold_mariano_test_differentials(const double* d, size_t n,
                                                                    const datamunge_stats_DieboldMarianoOptions* options,
                                                                    datamunge_stats_DieboldMarianoTest* out) {
  if (n < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: need at least three forecast errors");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(d[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: values must be finite");
  size_t h = options->horizon;
  if (h < 1 || h > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "diebold_mariano_test: horizon must be between 1 and the number of errors");
  double mean = 0;
  for (size_t i = 0; i < n; ++i) mean += d[i];
  mean /= (double)n;
  double v = dm_long_run(d, n, mean, h, options->variance);
  if (!(v > 0)) {
    if (h == 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: variance of the loss differential is zero");
    h = 1;
    v = dm_long_run(d, n, mean, 1, options->variance);
    if (!(v > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: variance of the loss differential is zero");
  }
  const double nn = (double)n, hh = (double)h;
  datamunge_stats_DieboldMarianoTest r = {0, 0, 0, 0, 0, 0, 0};
  r.observations = n;
  r.horizon_used = h;
  r.mean_differential = mean;
  r.variance = v;
  r.correction = sqrt((nn + 1 - 2 * hh + (hh / nn) * (hh - 1)) / nn);
  r.statistic = r.correction * mean / sqrt(v);
  const double df = nn - 1;
  double p = 0;
  switch (options->alternative) {
    case DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED:
      DATAMUNGE_TRY(upper_t(fabs(r.statistic), df, &p));
      p = 2 * p;
      break;
    case DATAMUNGE_STATS_ALTERNATIVE_LESS: DATAMUNGE_TRY(upper_t(-r.statistic, df, &p)); break;
    case DATAMUNGE_STATS_ALTERNATIVE_GREATER: DATAMUNGE_TRY(upper_t(r.statistic, df, &p)); break;
  }
  r.p_value = p;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_diebold_mariano_test(const double* e1, size_t n1, const double* e2, size_t n2,
                                                      const datamunge_stats_DieboldMarianoOptions* options,
                                                      datamunge_stats_DieboldMarianoTest* out) {
  if (n1 != n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: error series must have equal length");
  if (!(options->power > 0) || !isfinite(options->power))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diebold_mariano_test: loss power must be positive");
  double* d = NULL;
  if (n1 > 0) {
    d = (double*)datamunge_alloc(n1 * sizeof(double));
    if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "diebold_mariano_test: out of memory");
  }
  for (size_t t = 0; t < n1; ++t) d[t] = pow(fabs(e1[t]), options->power) - pow(fabs(e2[t]), options->power);
  const datamunge_status s = datamunge_stats_diebold_mariano_test_differentials(d, n1, options, out);
  datamunge_free(d);
  return s;
}
