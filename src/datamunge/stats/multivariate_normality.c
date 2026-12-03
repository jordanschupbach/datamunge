/** @file multivariate_normality.c
 *  @brief Mardia and Henze-Zirkler tests on whitened centered observations. */
#include <datamunge/stats/multivariate_normality.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/* Whitens with the empirical covariance (divisor n); z is n x p row-major, owned by the caller. */
static datamunge_status whiten(datamunge_cmat_f64 x, long double** out) {
  const size_t n = x.rows, p = x.cols;
  int finite = 1;
  for (size_t i = 0; finite && i < n; ++i)
    for (size_t j = 0; finite && j < p; ++j)
      if (!isfinite(AT(x, i, j))) finite = 0;
  if (p == 0 || n <= p || n - p < 2 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multivariate normality: require finite data and at least two more rows than columns");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(long double)) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multivariate normality: dense workspace exceeds storage capacity");
  long double* centered = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* u = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* s = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* v = (long double*)datamunge_calloc(p * p, sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!centered || !u || !s || !v) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "multivariate normality: out of memory");
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    const long double baseline = (long double)AT(x, 0, j);
    long double mean = 0, peak = 0;
    for (size_t i = 0; i < n; ++i) {
      centered[i * p + j] = AT(x, i, j) - baseline;
      mean += centered[i * p + j];
    }
    mean /= n;
    for (size_t i = 0; i < n; ++i) {
      centered[i * p + j] -= mean;
      const long double a = fabsl(centered[i * p + j]);
      peak = peak < a ? a : peak;
    }
    if (peak == 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "multivariate normality: constant feature");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) centered[i * p + j] /= peak;
  }
  {
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(centered, n, p), 0.0L, 60, datamunge_mat_ld_of(u, n, p), s,
                                 datamunge_mat_ld_of(v, p, p), &info);
    if (st != DATAMUNGE_OK) goto done;
    if (!info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "multivariate normality: centered factorization failed");
      goto done;
    }
    const long double rcond = (long double)((double)n * DBL_EPSILON);
    if (datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, rcond) != p) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "multivariate normality: singular covariance");
      goto done;
    }
    const long double factor_n = sqrtl((long double)n);
    for (size_t k = 0; k < n * p; ++k) u[k] *= factor_n;
  }
done:
  datamunge_free(centered);
  datamunge_free(s);
  datamunge_free(v);
  if (st != DATAMUNGE_OK) {
    datamunge_free(u);
    u = NULL;
  }
  *out = u;
  return st;
}

static long double dot(const long double* z, size_t p, size_t i, size_t j) {
  long double value = 0;
  for (size_t k = 0; k < p; ++k) value += z[i * p + k] * z[j * p + k];
  return value;
}

static long double distance(const long double* z, size_t p, size_t i, size_t j) {
  long double value = 0;
  for (size_t k = 0; k < p; ++k) {
    const long double difference = z[i * p + k] - z[j * p + k];
    value += difference * difference;
  }
  return value;
}

datamunge_status datamunge_stats_mardia_test(datamunge_cmat_f64 observations, datamunge_stats_MardiaTestResult* out) {
  long double* z = NULL;
  DATAMUNGE_TRY(whiten(observations, &z));
  const size_t rows = observations.rows, cols = observations.cols;
  const long double n = (long double)rows, p = (long double)cols;
  long double skewness = 0, kurtosis = 0;
  for (size_t i = 0; i < rows; ++i) {
    const long double squared_length = dot(z, cols, i, i);
    skewness += squared_length * squared_length * squared_length;
    kurtosis += squared_length * squared_length;
    for (size_t j = 0; j < i; ++j) {
      const long double product = dot(z, cols, i, j);
      skewness += 2 * product * product * product;
    }
  }
  datamunge_free(z);
  {
    const long double t = skewness / n / n;
    skewness = 0.0L < t ? t : 0.0L;
  }
  kurtosis /= n;
  const long double correction = n < 20 ? (p + 1) * (n + 1) * (n + 3) / (n * ((n + 1) * (p + 1) - 6)) : 1.0L;
  const double df = (double)(p * (p + 1) * (p + 2) / 6);
  const double skew = (double)(n * correction * skewness / 6);
  const double kurt = (double)((kurtosis - p * (p + 2)) * sqrtl(n / (8 * p * (p + 2))));
  double kurt_p = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(kurt, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &kurt_p));
  out->skewness = (double)skewness;
  out->kurtosis = (double)kurtosis;
  out->skewness_chi_squared = skew;
  out->skewness_df = df;
  out->skewness_p_value = datamunge_stats_detail_chi_squared_test_survival(skew, df);
  out->kurtosis_z = kurt;
  out->kurtosis_p_value = kurt_p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_henze_zirkler_test(datamunge_cmat_f64 observations,
                                                    datamunge_stats_HenzeZirklerTestResult* out) {
  long double* z = NULL;
  DATAMUNGE_TRY(whiten(observations, &z));
  const size_t rows = observations.rows, cols = observations.cols;
  const long double n = (long double)rows, p = (long double)cols;
  const long double b2 = .5L * powl(n * (2 * p + 1) / 4, 2 / (p + 4));
  const long double a = 1 + 2 * b2, wb = (1 + b2) * (1 + 3 * b2);
  const long double d = b2 / (2 * (1 + b2));
  long double pairs = n, single = 0;
  for (size_t i = 0; i < rows; ++i) {
    single += expl(-d * dot(z, cols, i, i));
    for (size_t j = 0; j < i; ++j) pairs += 2 * expl(-b2 * distance(z, cols, i, j) / 2);
  }
  datamunge_free(z);
  const long double raw = pairs / n - 2 * powl(1 + b2, -p / 2) * single + n * powl(a, -p / 2);
  const long double statistic = 0.0L < raw ? raw : 0.0L;

  const long double u = b2 / a, v = b2 * (b2 / wb);
  const long double mean = 1 - powl(a, -p / 2) * (1 + p * u + p * (p + 2) * u * u / 2);
  const long double variance = 2 * powl(1 + 4 * b2, -p / 2) +
                               2 * powl(a, -p) * (1 + 2 * p * u * u + 3 * p * (p + 2) * u * u * u * u / 4) -
                               4 * powl(wb, -p / 2) * (1 + 3 * p * v / 2 + p * (p + 2) * v * v / 2);
  if (!(mean > 0 && variance > 0))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "Henze-Zirkler: lognormal reference moments could not be resolved");
  const long double variance_log = log1pl(variance / mean / mean);
  const long double mean_log = logl(mean) - variance_log / 2, sd_log = sqrtl(variance_log);
  const double z_statistic = (double)((logl(statistic) - mean_log) / sd_log);
  double pv = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z_statistic, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &pv));
  out->statistic = (double)statistic;
  out->bandwidth = (double)sqrtl(b2);
  out->mean_log = (double)mean_log;
  out->standard_deviation_log = (double)sd_log;
  out->p_value = pv;
  return DATAMUNGE_OK;
}
