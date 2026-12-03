/** @file empirical_covariance.c
 *  @brief Shared wide-precision empirical covariance with common data scaling. */
#include "empirical_covariance.h"

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define OBS(i, j) observations.data[(ptrdiff_t)(i) * observations.row_stride + (ptrdiff_t)(j) * observations.col_stride]

void datamunge_stats_EmpiricalCovariance_clear(datamunge_stats_EmpiricalCovariance* result) {
  if (!result) return;
  datamunge_free(result->data);
  datamunge_free(result->covariance);
  datamunge_free(result->location);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_empirical_covariance(datamunge_cmat_f64 observations, int assume_centered,
                                                      datamunge_stats_EmpiricalCovariance* out) {
  const size_t n = observations.rows, p = observations.cols;
  int invalid = n == 0 || (!assume_centered && n == 1) || p == 0;
  for (size_t i = 0; i < n && !invalid; ++i)
    for (size_t j = 0; j < p && !invalid; ++j) invalid = !isfinite(OBS(i, j));
  if (invalid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical covariance: invalid or insufficient data");
  /* The capacity of a std::vector<long double> (PTRDIFF_MAX / sizeof(long double)). */
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double);
  if (n > capacity / p || p > capacity / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "empirical covariance: dense workspace exceeds storage capacity");

  datamunge_stats_EmpiricalCovariance r;
  memset(&r, 0, sizeof r);
  r.rows = n;
  r.cols = p;
  r.scale = 1;
  r.data = (long double*)datamunge_calloc(n * p, sizeof(long double));
  r.covariance = (long double*)datamunge_calloc(p * p, sizeof(long double));
  r.location = (double*)datamunge_calloc(p, sizeof(double));
  if (!r.data || !r.covariance || !r.location) {
    datamunge_stats_EmpiricalCovariance_clear(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "empirical covariance: out of memory");
  }
  long double* data = r.data;
  long double* cov = r.covariance;
  long double peak = 0;
  for (size_t j = 0; j < p; ++j) {
    const long double origin = assume_centered ? 0.0L : (long double)OBS(0, j);
    long double offset = 0;
    for (size_t i = 0; i < n; ++i) {
      data[i * p + j] = OBS(i, j) - origin;
      if (!assume_centered) offset += data[i * p + j];
    }
    offset /= n;
    r.location[j] = (double)(origin + offset);
    for (size_t i = 0; i < n; ++i) {
      data[i * p + j] -= offset;
      const long double a = fabsl(data[i * p + j]);
      peak = peak < a ? a : peak;
    }
  }
  if (peak > 0) {
    r.scale = peak;
    for (size_t k = 0; k < n * p; ++k) data[k] /= peak;
  }
  /* Accumulate by row so each observation and the covariance triangle stream contiguously. */
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) cov[j * p + k] += data[i * p + j] * data[i * p + k];
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k) cov[j * p + k] = cov[k * p + j] = cov[j * p + k] / n;
  *out = r;
  return DATAMUNGE_OK;
}
