/** @file tolerance_limits.c
 *  @brief Normal-theory and distribution-free tolerance limits. */
#include <datamunge/stats/tolerance_limits.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/noncentral_distributions.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double SQRT2 = 1.4142135623730951;
static const double PI = 3.141592653589793;

static datamunge_status check_level(double value, const char* name) {
  if (!(value > 0 && value < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tolerance: %s must be in (0, 1)", name);
  return DATAMUNGE_OK;
}

static double phi(double x) { return .5 * erfc(-x / SQRT2); }

static datamunge_status half_width(double z, double coverage, double* out) {
  double q = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile((1 + coverage) / 2, 0.0, 1.0, &q));
  double lo = 0, hi = q + fabs(z) + 1;
  for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; ++it) {
    const double mid = .5 * (lo + hi);
    if (phi(z + mid) - phi(z - mid) < coverage)
      lo = mid;
    else
      hi = mid;
  }
  *out = .5 * (lo + hi);
  return DATAMUNGE_OK;
}

enum { PANELS = 4000 };

static datamunge_status confidence_at(const double* weight, const double* r2, double df, double k, double* out) {
  double total = 0;
  for (int i = 0; i <= PANELS; ++i) {
    double cdf = 0;
    DATAMUNGE_TRY(datamunge_random_chi_squared_cdf(df * r2[i] / (k * k), df, &cdf));
    total += weight[i] * (1 - cdf);
  }
  *out = total;
  return DATAMUNGE_OK;
}

static datamunge_status exact_two_sided_factor(size_t n, double coverage, double confidence, double* out) {
  const double nd = (double)n, df = nd - 1;
  const double top = 10 / sqrt(nd), h = top / PANELS;
  double* weight = (double*)datamunge_calloc(PANELS + 1, sizeof(double));
  double* r2 = (double*)datamunge_calloc(PANELS + 1, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!weight || !r2) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "normal_tolerance_factor: out of memory");
    goto done;
  }
  for (int i = 0; i <= PANELS; ++i) {
    const double z = i * h;
    const double simpson = (i == 0 || i == PANELS) ? 1 : (i % 2 ? 4 : 2);
    weight[i] = simpson * h / 3 * sqrt(2 * nd / PI) * exp(-nd * z * z / 2);
    double r = 0;
    if ((st = half_width(z, coverage, &r)) != DATAMUNGE_OK) goto done;
    r2[i] = r * r;
  }
  {
    double q = 0, c = 0;
    if ((st = datamunge_random_normal_quantile((1 + coverage) / 2, 0.0, 1.0, &q)) != DATAMUNGE_OK) goto done;
    double lo = q * .5, hi = 2 * lo + 1;
    for (;;) {
      if ((st = confidence_at(weight, r2, df, hi, &c)) != DATAMUNGE_OK) goto done;
      if (!(c < confidence)) break;
      hi *= 2;
    }
    for (int it = 0; it < 200 && hi - lo > 1e-12 * hi; ++it) {
      const double mid = .5 * (lo + hi);
      if ((st = confidence_at(weight, r2, df, mid, &c)) != DATAMUNGE_OK) goto done;
      if (c < confidence)
        lo = mid;
      else
        hi = mid;
    }
    *out = .5 * (lo + hi);
  }
done:
  datamunge_free(weight);
  datamunge_free(r2);
  return st;
}

static double binomial_lower_tail(long long k, size_t n, double p) {
  if (k < 0) return 0;
  double total = 0;
  const double nd = (double)n;
  for (long long j = 0; j <= k && j <= (long long)n; ++j) {
    const double jd = (double)j;
    total += exp(lgamma(nd + 1) - lgamma(jd + 1) - lgamma(nd - jd + 1) + jd * log(p) + (nd - jd) * log1p(-p));
  }
  return 1.0 < total ? 1.0 : total;
}

datamunge_status datamunge_stats_normal_tolerance_factor(size_t n, double coverage, double confidence,
                                                         datamunge_stats_ToleranceSide side,
                                                         datamunge_stats_NormalToleranceMethod method, double* out) {
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_tolerance_factor: need at least two observations");
  DATAMUNGE_TRY(check_level(coverage, "coverage"));
  DATAMUNGE_TRY(check_level(confidence, "confidence"));
  const double nd = (double)n;
  if (side != DATAMUNGE_STATS_TOLERANCE_TWO_SIDED) {
    double zc = 0, q = 0;
    DATAMUNGE_TRY(datamunge_random_normal_quantile(coverage, 0.0, 1.0, &zc));
    DATAMUNGE_TRY(datamunge_random_noncentral_t_quantile(confidence, nd - 1, zc * sqrt(nd), 1, &q));
    *out = q / sqrt(nd);
    return DATAMUNGE_OK;
  }
  if (method == DATAMUNGE_STATS_NORMAL_TOLERANCE_HOWE) {
    double z = 0, chi = 0;
    DATAMUNGE_TRY(datamunge_random_normal_quantile((1 + coverage) / 2, 0.0, 1.0, &z));
    DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(1 - confidence, nd - 1, &chi));
    *out = sqrt((nd - 1) * (1 + 1 / nd) * z * z / chi);
    return DATAMUNGE_OK;
  }
  return exact_two_sided_factor(n, coverage, confidence, out);
}

datamunge_status datamunge_stats_normal_tolerance_interval(const double* x, size_t size, double coverage,
                                                           double confidence, datamunge_stats_ToleranceSide side,
                                                           datamunge_stats_NormalToleranceMethod method,
                                                           datamunge_stats_ToleranceInterval* out) {
  int finite = 1;
  for (size_t i = 0; finite && i < size; ++i) finite = isfinite(x[i]);
  if (size < 2 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_tolerance_interval: need at least two finite values");
  const double n = (double)size;
  double mean = 0, ss = 0;
  for (size_t i = 0; i < size; ++i) mean += x[i] / n;
  for (size_t i = 0; i < size; ++i) ss += (x[i] - mean) * (x[i] - mean);
  const double sd = sqrt(ss / (n - 1));
  if (!(sd > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "normal_tolerance_interval: sample standard deviation must be positive");
  memset(out, 0, sizeof *out);
  out->feasible = 1;
  DATAMUNGE_TRY(datamunge_stats_normal_tolerance_factor(size, coverage, confidence, side, method, &out->factor));
  out->lower = side == DATAMUNGE_STATS_TOLERANCE_UPPER ? -INFINITY : mean - out->factor * sd;
  out->upper = side == DATAMUNGE_STATS_TOLERANCE_LOWER ? INFINITY : mean + out->factor * sd;
  out->achieved_confidence = confidence;
  return DATAMUNGE_OK;
}

static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

datamunge_status datamunge_stats_nonparametric_tolerance_interval(const double* x, size_t n, double coverage,
                                                                  double confidence,
                                                                  datamunge_stats_ToleranceSide side,
                                                                  datamunge_stats_ToleranceInterval* out) {
  int finite = 1;
  for (size_t i = 0; finite && i < n; ++i) finite = isfinite(x[i]);
  if (n == 0 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonparametric_tolerance_interval: need nonempty finite values");
  DATAMUNGE_TRY(check_level(coverage, "coverage"));
  DATAMUNGE_TRY(check_level(confidence, "confidence"));
  double* sorted = (double*)datamunge_calloc(n, sizeof(double));
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "nonparametric_tolerance_interval: out of memory");
  memcpy(sorted, x, n * sizeof(double));
  qsort(sorted, n, sizeof(double), ascending);
  const long long nl = (long long)n;
  memset(out, 0, sizeof *out);
  out->lower = -INFINITY;
  out->upper = INFINITY;
  if (side == DATAMUNGE_STATS_TOLERANCE_TWO_SIDED) {
    size_t best = 0;
    for (size_t r = 1; 2 * r <= n; ++r) {
      if (binomial_lower_tail(nl - 2 * (long long)r, n, coverage) >= confidence)
        best = r;
      else
        break;
    }
    const size_t r = best < 1 ? 1 : best;
    out->achieved_confidence = binomial_lower_tail(nl - 2 * (long long)r, n, coverage);
    out->feasible = best > 0;
    if (out->feasible) {
      out->lower_rank = r;
      out->upper_rank = n - r + 1;
      out->lower = sorted[r - 1];
      out->upper = sorted[n - r];
    }
  } else {
    size_t m = n + 1;
    for (size_t k = 1; k <= n; ++k)
      if (binomial_lower_tail((long long)k - 1, n, coverage) >= confidence) {
        m = k;
        break;
      }
    out->feasible = m <= n;
    out->achieved_confidence = binomial_lower_tail((long long)(m < n ? m : n) - 1, n, coverage);
    if (out->feasible) {
      if (side == DATAMUNGE_STATS_TOLERANCE_UPPER) {
        out->upper_rank = m;
        out->upper = sorted[m - 1];
      } else {
        out->lower_rank = n - m + 1;
        out->lower = sorted[n - m];
      }
    }
  }
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}
