/** @file tail_index.c
 *  @brief Order-statistic tail-index estimators and their asymptotic variances.
 */
#include <datamunge/stats/tail_index.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief log 2 (std::numbers::ln2). */
static const double tail_ln2 = 0.693147180559945309417232121458176568;

/** @brief Largest admissible k for a method and sample size. */
static size_t tail_max_k(datamunge_stats_TailIndexMethod method, size_t n) {
  return method == DATAMUNGE_STATS_TAIL_INDEX_PICKANDS ? n / 4 : n - 1;
}

/** @brief Asymptotic variance factor k Var(xi hat) at xi. */
static double tail_variance_factor(datamunge_stats_TailIndexMethod method, double xi) {
  switch (method) {
  case DATAMUNGE_STATS_TAIL_INDEX_HILL:
    return xi * xi;
  case DATAMUNGE_STATS_TAIL_INDEX_PICKANDS: {
    /* xi^2 (2^(2xi+1) + 1) / (2 (2^xi - 1) log 2)^2, with limit 3 / (4 log^4 2) at xi = 0. */
    const double l2 = tail_ln2;
    if (fabs(xi) < 1e-8) return 3 / (4 * pow(l2, 4));
    const double d = 2 * expm1(xi * l2) * l2;
    return xi * xi * (exp2(2 * xi + 1) + 1) / (d * d);
  }
  case DATAMUNGE_STATS_TAIL_INDEX_MOMENT:
    if (xi >= 0) return 1 + xi * xi;
    return (1 - xi) * (1 - xi) * (1 - 2 * xi) *
           (4 - 8 * (1 - 2 * xi) / (1 - 3 * xi) + (5 - 11 * xi) * (1 - 2 * xi) / ((1 - 3 * xi) * (1 - 4 * xi)));
  }
  return 0.0;
}

/** @brief Estimate at k from @p n data sorted ascending. */
static datamunge_stats_TailIndexEstimate tail_estimate_sorted(const double* x, size_t n, size_t k,
                                                              datamunge_stats_TailIndexMethod method, double zq) {
  /* x[n - i] is X_{n-i+1:n}; the threshold X_{n-k:n} is x[n - k - 1]. */
  datamunge_stats_TailIndexEstimate e;
  memset(&e, 0, sizeof e);
  e.k = k;
  e.threshold = x[n - k - 1];
  if (method == DATAMUNGE_STATS_TAIL_INDEX_PICKANDS) {
    const double a = x[n - k], b = x[n - 2 * k], c = x[n - 4 * k];
    e.estimate = log((a - b) / (b - c)) / tail_ln2;
  } else {
    const double lt = log(e.threshold);
    double m1 = 0, m2 = 0;
    for (size_t i = 1; i <= k; ++i) {
      const double d = log(x[n - i]) - lt;
      m1 += d, m2 += d * d;
    }
    m1 /= (double)k, m2 /= (double)k;
    e.estimate = method == DATAMUNGE_STATS_TAIL_INDEX_HILL ? m1 : m1 + 1 - 0.5 / (1 - m1 * m1 / m2);
  }
  e.standard_error = sqrt(tail_variance_factor(method, e.estimate) / (double)k);
  e.lower = e.estimate - zq * e.standard_error, e.upper = e.estimate + zq * e.standard_error;
  return e;
}

/** @brief Ascending order of doubles for qsort. */
static int tail_compare(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Validates the data and confidence and returns a sorted copy (NULL when n == 0). */
static datamunge_status tail_sorted_data(const double* data, size_t n, double confidence, double** out) {
  *out = NULL;
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(data[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tail_index: data must be finite");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tail_index: confidence must be in (0, 1)");
  if (n == 0) return DATAMUNGE_OK;
  double* x = (double*)datamunge_alloc(n * sizeof(double));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "tail_index: out of memory");
  memcpy(x, data, n * sizeof(double));
  qsort(x, n, sizeof(double), tail_compare);
  *out = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_tail_index(const double* data, size_t n, size_t k,
                                            datamunge_stats_TailIndexMethod method, double confidence,
                                            datamunge_stats_TailIndexEstimate* out) {
  double* x = NULL;
  DATAMUNGE_TRY(tail_sorted_data(data, n, confidence, &x));
  datamunge_status status = DATAMUNGE_OK;
  const size_t kmin = method == DATAMUNGE_STATS_TAIL_INDEX_MOMENT ? 2 : 1;
  double zq = 0;
  if (n < 2 || k < kmin || k > tail_max_k(method, n)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tail_index: k out of range for this method and sample size");
  } else if (method != DATAMUNGE_STATS_TAIL_INDEX_PICKANDS && !(x[n - k - 1] > 0)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "tail_index: Hill and moment estimators need a positive threshold X_{n-k}");
  } else if ((status = datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &zq)) == DATAMUNGE_OK) {
    *out = tail_estimate_sorted(x, n, k, method, zq);
  }
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_stats_tail_index_path(const double* data, size_t n, datamunge_stats_TailIndexMethod method,
                                                 size_t k_min, size_t k_max, double confidence,
                                                 datamunge_stats_TailIndexEstimate** out, size_t* count) {
  *out = NULL;
  *count = 0;
  double* x = NULL;
  DATAMUNGE_TRY(tail_sorted_data(data, n, confidence, &x));
  const size_t lowest = method == DATAMUNGE_STATS_TAIL_INDEX_MOMENT ? 2 : 1;
  datamunge_status status = DATAMUNGE_OK;
  double zq = 0;
  if (k_min < lowest || k_min > k_max) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tail_index_path: need lowest admissible k <= k_min <= k_max");
    goto done;
  }
  if ((status = datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &zq)) != DATAMUNGE_OK) goto done;
  if (n < 2) goto done;
  {
    const size_t admissible = tail_max_k(method, n);
    const size_t top = admissible < k_max ? admissible : k_max;
    if (top < k_min) goto done;
    datamunge_stats_TailIndexEstimate* e =
        (datamunge_stats_TailIndexEstimate*)datamunge_alloc((top - k_min + 1) * sizeof *e);
    if (!e) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "tail_index_path: out of memory");
      goto done;
    }
    size_t m = 0;
    for (size_t k = k_min; k <= top; ++k) {
      if (method != DATAMUNGE_STATS_TAIL_INDEX_PICKANDS && !(x[n - k - 1] > 0)) break;
      e[m++] = tail_estimate_sorted(x, n, k, method, zq);
    }
    if (m == 0) {
      datamunge_free(e);
      e = NULL;
    }
    *out = e;
    *count = m;
  }
done:
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_stats_weissman_quantile(const double* data, size_t n, size_t k, double p, double* out) {
  if (!(p > 0 && p < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weissman_quantile: p must be in (0, 1)");
  datamunge_stats_TailIndexEstimate e;
  DATAMUNGE_TRY(datamunge_stats_tail_index(data, n, k, DATAMUNGE_STATS_TAIL_INDEX_HILL, 0.95, &e));
  const double nn = (double)n, kk = (double)k;
  *out = e.threshold * pow((kk + 1) / ((nn + 1) * p), e.estimate);
  return DATAMUNGE_OK;
}
