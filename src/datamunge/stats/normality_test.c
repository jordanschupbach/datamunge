/** @file normality_test.c
 *  @brief Shapiro-Francia W' from sorted data and Blom scores (long double moments). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/normality_test.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Ascending order of finite doubles. */
static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_shapiro_francia_test(const double* x, size_t size,
                                                      datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *sorted, *scores, n, r, w, u, v, mu, sigma, z;
  long double mean_x = 0.0, mean_m = 0.0, cov = 0.0, var_x = 0.0, var_m = 0.0;
  datamunge_status status = DATAMUNGE_OK;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, size, 5));
  if (size > 5000) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shapiro_francia_test: at most 5000 observations");
  n = (double)size;
  sorted = (double*)datamunge_alloc(2 * size * sizeof(double));
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "shapiro_francia_test: out of memory");
  scores = sorted + size;
  memcpy(sorted, x, size * sizeof(double));
  qsort(sorted, size, sizeof(double), compare_double);
  for (i = 0; i < size && status == DATAMUNGE_OK; ++i)
    status = datamunge_random_normal_quantile(((double)(i + 1) - 0.375) / (n + 0.25), 0.0, 1.0, &scores[i]);
  if (status != DATAMUNGE_OK) {
    datamunge_free(sorted);
    return status;
  }
  for (i = 0; i < size; ++i) {
    mean_x += (long double)sorted[i] / n;
    mean_m += (long double)scores[i] / n;
  }
  for (i = 0; i < size; ++i) {
    const long double dx = sorted[i] - mean_x;
    const long double dm = scores[i] - mean_m;
    cov += dx * dm;
    var_x += dx * dx;
    var_m += dm * dm;
  }
  datamunge_free(sorted);
  if (!(var_x > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shapiro_francia_test: sample is constant");
  {
    const double c = (double)(cov / sqrtl(var_x) / sqrtl(var_m));
    const double t = c < -1.0 ? -1.0 : c;
    r = 1.0 < t ? 1.0 : t;
  }
  w = r * r;
  u = log(n);
  v = log(u);
  mu = -1.2725 + 1.0521 * (v - u);
  sigma = 1.0308 - 0.26758 * (v + 2.0 / u);
  z = (log(1.0 - w) - mu) / sigma;
  result.statistic = w;
  result.estimate1 = w;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &result.p_value));
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(
      &result, datamunge_text_of("Shapiro-Francia normality test")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}
