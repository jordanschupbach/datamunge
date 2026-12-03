/** @file covariance_shrinkage.c
 *  @brief Ledoit-Wolf and Gaussian oracle-approximating spherical shrinkage
 *         (covariance_shrinkage.h). */
#include "empirical_covariance.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/covariance_shrinkage.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Empirical covariance plus trace, squared norm and spread to the spherical target. */
typedef struct cs_moments {
  datamunge_stats_EmpiricalCovariance e; /**< Working data and covariance. */
  long double trace;                     /**< Trace of the covariance. */
  long double squared;                   /**< Squared Frobenius norm. */
  long double spread;                    /**< Squared Frobenius distance to the spherical target. */
} cs_moments;

/** @brief std::lerp for long double, per the P0811R3 reference algorithm. */
static long double cs_lerp(long double a, long double b, long double t) {
  long double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

/** @brief std::clamp(v, 0.0L, 1.0L). */
static long double cs_clamp01(long double v) {
  const long double t = v < 0.0L ? 0.0L : v;
  return 1.0L < t ? 1.0L : t;
}

static datamunge_status cs_empirical(datamunge_cmat_f64 observations, int assume_centered, cs_moments* m) {
  size_t      p, j, k;
  long double target;
  memset(m, 0, sizeof *m);
  DATAMUNGE_TRY(datamunge_stats_empirical_covariance(observations, assume_centered, &m->e));
  p = m->e.cols;
  for (j = 0; j < p; ++j) m->trace += m->e.covariance[j * p + j];
  target = m->trace / p;
  for (j = 0; j < p; ++j)
    for (k = 0; k <= j; ++k) {
      const long double value        = m->e.covariance[j * p + k];
      const long double difference   = j == k ? value - target : value;
      const int         multiplicity = j == k ? 1 : 2;
      m->squared += multiplicity * value * value;
      m->spread += multiplicity * difference * difference;
    }
  return DATAMUNGE_OK;
}

/** @brief Variation of the empirical covariance estimated from centered outer products. */
static long double cs_variability(const cs_moments* m) {
  const size_t       n = m->e.rows, p = m->e.cols;
  const long double* data = m->e.data;
  long double        fourth = 0, variation, rounding;
  size_t             i, j, k;
  for (i = 0; i < n; ++i) {
    long double length = 0;
    for (j = 0; j < p; ++j) length += data[i * p + j] * data[i * p + j];
    fourth += length * length;
  }
  variation = fourth - n * m->squared;
  rounding  = 64 * LDBL_EPSILON * (n < p ? p : n) * fourth;
  if (variation <= rounding) {
    /* Recompute the squared residuals directly when the moment subtraction loses precision. */
    variation = 0;
    for (i = 0; i < n; ++i)
      for (j = 0; j < p; ++j)
        for (k = 0; k <= j; ++k) {
          const long double residual = data[i * p + j] * data[i * p + k] - m->e.covariance[j * p + k];
          variation += (j == k ? 1 : 2) * residual * residual;
        }
  }
  return (variation / n) / n;
}

/** @brief A covariance entry in original units, checked against the double range. */
static datamunge_status cs_restore(long double value, long double scale, int diagonal, double* out) {
  const long double restored = (value * scale) * scale;
  double            output;
  if (!isfinite(restored) || fabsl(restored) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "covariance shrinkage: fitted covariance exceeds double precision range");
  output = (double)restored;
  if (diagonal && value > 0 && output == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "covariance shrinkage: a positive variance underflows double precision");
  *out = output;
  return DATAMUNGE_OK;
}

/** @brief Mixes the covariance with its spherical target; consumes @p m. */
static datamunge_status cs_finish(cs_moments* m, long double shrinkage, datamunge_stats_CovarianceShrinkageResult* out) {
  const size_t                              p      = m->e.cols;
  const long double                         target = m->trace / p;
  datamunge_stats_CovarianceShrinkageResult r;
  datamunge_status                          s;
  size_t                                    j, k;
  memset(&r, 0, sizeof r);
  r.p          = p;
  r.covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  if (!r.covariance) {
    datamunge_stats_EmpiricalCovariance_clear(&m->e);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "covariance shrinkage: out of memory");
  }
  r.location    = m->e.location;
  m->e.location = NULL;
  r.shrinkage   = (double)shrinkage;
  s             = cs_restore(target, m->e.scale, 1, &r.target_variance);
  for (j = 0; j < p && s == DATAMUNGE_OK; ++j)
    for (k = 0; k <= j; ++k) {
      const long double value = cs_lerp(m->e.covariance[j * p + k], j == k ? target : 0, shrinkage);
      double            entry = 0;
      s                       = cs_restore(value, m->e.scale, j == k, &entry);
      if (s != DATAMUNGE_OK) break;
      r.covariance[j * p + k] = r.covariance[k * p + j] = entry;
    }
  datamunge_stats_EmpiricalCovariance_clear(&m->e);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_CovarianceShrinkageResult_clear(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ledoit_wolf_covariance(datamunge_cmat_f64 observations, int assume_centered,
                                                        datamunge_stats_CovarianceShrinkageResult* out) {
  cs_moments  m;
  long double shrinkage;
  DATAMUNGE_TRY(cs_empirical(observations, assume_centered, &m));
  shrinkage = m.spread == 0 ? 1 : cs_clamp01(cs_variability(&m) / m.spread);
  return cs_finish(&m, shrinkage, out);
}

datamunge_status datamunge_stats_oracle_approximating_covariance(datamunge_cmat_f64 observations,
                                                                 int                 assume_centered,
                                                                 datamunge_stats_CovarianceShrinkageResult* out) {
  cs_moments        m;
  long double       shrinkage;
  const long double n     = (long double)observations.rows;
  const long double ratio = 2.0L / observations.cols;
  DATAMUNGE_TRY(cs_empirical(observations, assume_centered, &m));
  shrinkage = m.spread == 0 ? 1
                            : cs_clamp01(((1 - ratio) * m.squared + m.trace * m.trace) / ((n + 1 - ratio) * m.spread));
  return cs_finish(&m, shrinkage, out);
}

void datamunge_stats_CovarianceShrinkageResult_clear(datamunge_stats_CovarianceShrinkageResult* result) {
  if (!result) return;
  datamunge_free(result->covariance);
  datamunge_free(result->location);
  memset(result, 0, sizeof *result);
}
