/** @file ks_test.c
 *  @brief Kolmogorov distribution, one-sample and two-sample KS statistics. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/ks_test.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Ascending order of finite doubles. */
static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief std::max(a, b). */
static double max_d(double a, double b) {
  return a < b ? b : a;
}

/** @brief Asymptotic two-sided Kolmogorov survival P(K > lambda) by the alternating series. */
static double kolmogorov_p_value(double lambda) {
  double sum = 0.0, t;
  int k;
  if (lambda < 0.2) return 1.0;
  for (k = 1; k <= 100; ++k) {
    const double term = ((k % 2 == 1) ? 1.0 : -1.0) * exp(-2.0 * (double)(k * k) * lambda * lambda);
    sum += term;
    if (fabs(term) < 1e-12) break;
  }
  t = 2.0 * sum;
  t = t < 0.0 ? 0.0 : t;
  return 1.0 < t ? 1.0 : t;
}

/** @brief Sets the label and moves @p result into @p out. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result,
                               const char* method) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

/** @brief Fills statistic and p-value from the one-sided discrepancies and effective size @p n. */
static void finish(datamunge_stats_HypothesisTestResult* result, datamunge_stats_Alternative alternative, double n,
                   double d_plus, double d_minus) {
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER) {
    result->statistic = d_plus;
    result->p_value = exp(-2.0 * n * d_plus * d_plus);
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    result->statistic = d_minus;
    result->p_value = exp(-2.0 * n * d_minus * d_minus);
  } else {
    const double d = max_d(d_plus, d_minus);
    double lambda;
    result->statistic = d;
    lambda = (sqrt(n) + 0.12 + 0.11 / sqrt(n)) * d;
    result->p_value = kolmogorov_p_value(lambda);
  }
}

/** @brief Shared one-sample statistic over an internal CDF. */
static datamunge_status ks_one_sample(const double* x, size_t size, datamunge_random_CdfFn cdf, void* context,
                                      datamunge_stats_Alternative alternative,
                                      datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *sorted, n, d_plus = 0.0, d_minus = 0.0;
  size_t idx;
  datamunge_status status = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, size, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  sorted = (double*)datamunge_alloc(size * sizeof(double));
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "ks_test: out of memory");
  memcpy(sorted, x, size * sizeof(double));
  qsort(sorted, size, sizeof(double), compare_double);
  n = (double)size;
  for (idx = 0; idx < size; ++idx) {
    double f = 0, i;
    status = cdf(context, sorted[idx], &f);
    if (status != DATAMUNGE_OK) break;
    i = (double)(idx + 1);
    d_plus = max_d(d_plus, i / n - f);
    d_minus = max_d(d_minus, f - (i - 1.0) / n);
  }
  datamunge_free(sorted);
  if (status != DATAMUNGE_OK) return status;
  result.alternative = alternative;
  result.parameter1 = n;
  finish(&result, alternative, n, d_plus, d_minus);
  return commit(out, &result, "One-sample Kolmogorov-Smirnov test");
}

/** @brief A user CDF and the running monotonicity check. */
typedef struct CheckedCdf {
  datamunge_random_CdfFn cdf;
  void* context;
  double previous;
} CheckedCdf;

/** @brief Evaluates the user CDF and requires values in [previous, 1]. */
static datamunge_status checked_cdf(void* context, double x, double* out) {
  CheckedCdf* c = (CheckedCdf*)context;
  double value = 0;
  DATAMUNGE_TRY(c->cdf(c->context, x, &value));
  if (!(value >= c->previous && value <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KS: reference CDF must be nondecreasing and in [0, 1]");
  c->previous = value;
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ks_test_one_sample(const double* x, size_t n, datamunge_random_CdfFn cdf,
                                                    void* context, datamunge_stats_Alternative alternative,
                                                    datamunge_stats_HypothesisTestResult* out) {
  CheckedCdf c;
  if (!cdf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KS: missing reference CDF");
  c.cdf = cdf;
  c.context = context;
  c.previous = 0;
  return ks_one_sample(x, n, checked_cdf, &c, alternative, out);
}

/** @brief Normal(mean, sd) parameters. */
typedef struct NormalParams {
  double mean, sd;
} NormalParams;

/** @brief Normal CDF through erfc. */
static datamunge_status normal_cdf(void* context, double v, double* out) {
  const NormalParams* p = (const NormalParams*)context;
  *out = .5 * erfc(-(v - p->mean) / (p->sd * sqrt(2.0)));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ks_test_one_sample_normal(const double* x, size_t n, double mean, double sd,
                                                           datamunge_stats_Alternative alternative,
                                                           datamunge_stats_HypothesisTestResult* out) {
  NormalParams p;
  if (!isfinite(mean) || !isfinite(sd) || sd <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KS: finite mean and positive finite sd required");
  p.mean = mean;
  p.sd = sd;
  return ks_one_sample(x, n, normal_cdf, &p, alternative, out);
}

/** @brief Uniform(lower, upper) bounds. */
typedef struct UniformParams {
  double lower, upper;
} UniformParams;

/** @brief Clamped uniform CDF. */
static datamunge_status uniform_cdf(void* context, double v, double* out) {
  const UniformParams* p = (const UniformParams*)context;
  const double f = (v - p->lower) / (p->upper - p->lower);
  const double t = f < 0.0 ? 0.0 : f;
  *out = 1.0 < t ? 1.0 : t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ks_test_one_sample_uniform(const double* x, size_t n, double lower, double upper,
                                                            datamunge_stats_Alternative alternative,
                                                            datamunge_stats_HypothesisTestResult* out) {
  UniformParams p;
  if (!isfinite(lower) || !isfinite(upper) || !(upper > lower))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ks_test_one_sample_uniform: upper must exceed lower");
  p.lower = lower;
  p.upper = upper;
  return ks_one_sample(x, n, uniform_cdf, &p, alternative, out);
}

/** @brief Number of elements of ascending @p a that are <= v (std::upper_bound offset). */
static size_t upper_bound_count(const double* a, size_t n, double v) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v < a[mid])
      hi = mid;
    else
      lo = mid + 1;
  }
  return lo;
}

datamunge_status datamunge_stats_ks_test_two_sample(const double* x, size_t nx, const double* y, size_t ny,
                                                    datamunge_stats_Alternative alternative,
                                                    datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *sx, *sy, *combined, n1, n2, d_plus = 0.0, d_minus = 0.0, n_e;
  size_t i, total;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  total = nx + ny;
  sx = (double*)datamunge_alloc(2 * total * sizeof(double));
  if (!sx) return datamunge_error(DATAMUNGE_NO_MEMORY, "ks_test_two_sample: out of memory");
  sy = sx + nx;
  combined = sx + total;
  memcpy(sx, x, nx * sizeof(double));
  memcpy(sy, y, ny * sizeof(double));
  qsort(sx, nx, sizeof(double), compare_double);
  qsort(sy, ny, sizeof(double), compare_double);
  n1 = (double)nx;
  n2 = (double)ny;
  memcpy(combined, sx, total * sizeof(double));
  qsort(combined, total, sizeof(double), compare_double);
  for (i = 0; i < total; ++i) {
    const double v = combined[i];
    const double f1 = (double)upper_bound_count(sx, nx, v) / n1;
    const double f2 = (double)upper_bound_count(sy, ny, v) / n2;
    d_plus = max_d(d_plus, f1 - f2);
    d_minus = max_d(d_minus, f2 - f1);
  }
  datamunge_free(sx);
  n_e = n1 * n2 / (n1 + n2);
  result.alternative = alternative;
  result.parameter1 = n1;
  result.parameter2 = n2;
  finish(&result, alternative, n_e, d_plus, d_minus);
  return commit(out, &result, "Two-sample Kolmogorov-Smirnov test");
}
