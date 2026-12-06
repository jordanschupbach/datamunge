/** @file additional_tests.c
 *  @brief Native classical tests and bounded exhaustive null enumerations (additional_tests.h).
 *
 *  Sorting uses a private merge sort of finite values (the sorted values are unique, and the
 *  order of +0 and -0 does not change any statistic). Group relabelings are visited in
 *  lexicographic order by a private next-permutation step (Narayana Pandita's algorithm).
 */
#include <datamunge/stats/additional_tests.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/fisher_exact_test.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const char k_oom[] = "additional test: out of memory";
static const double k_sqrt2 = 1.41421356237309504880;
static const double k_pi = 3.14159265358979323846;

/** @brief Allocates @p count elements of @p size bytes (one byte for zero; NULL on overflow). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

/** @brief Fills @p out with an owned statistic, tail probability and method label. */
static datamunge_status test_result(double statistic, double p, const char* method,
                                    datamunge_stats_HypothesisTestResult* result) {
  *result = datamunge_stats_HypothesisTestResult_init();
  result->statistic = statistic;
  result->p_value = p;
  return datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method));
}

/** @brief Moves a complete @p result into @p out (releasing what @p out held). */
static void replace(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result) {
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
}

/** @brief Stable bottom-up merge sort of @p n finite doubles (@p tmp holds n more). */
static void sort_values(double* a, double* tmp, size_t n) {
  size_t width, lo, i, j, k, mid, hi;
  double *src = a, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = src[j] < src[i] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != a) memcpy(a, src, n * sizeof *a);
}

/** @brief Validates a finite nonempty sample and computes its long double mean. */
static datamunge_status sample_mean(const double* x, size_t n, long double* mean) {
  size_t i;
  long double m = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 1));
  for (i = 0; i < n; ++i) m += (long double)x[i] / (long double)n;
  *mean = m;
  return DATAMUNGE_OK;
}

/** @brief Validates a known standard deviation and converts it to a standard error. */
static datamunge_status known_error(double sigma, size_t n, long double* error) {
  long double e;
  if (!(sigma > 0) || !isfinite(sigma))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "z test: standard deviation must be positive and finite");
  e = (long double)sigma / sqrtl((long double)n);
  if (!(e > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "z test: standard error underflow");
  *error = e;
  return DATAMUNGE_OK;
}

/** @brief Fitted-normal KS distance of @p sample (sorted in place; @p tmp holds n scratch values). */
static datamunge_status fitted_normal_distance(double* sample, double* tmp, size_t n, double* out) {
  datamunge_stats_TestMoments moments;
  long double scale;
  double distance = 0;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(sample, n, &moments));
  if (!(moments.variance > 0) || !isfinite(moments.variance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lilliefors test: sample must have finite positive variance");
  scale = sqrtl(moments.variance);
  sort_values(sample, tmp, n);
  for (i = 0; i < n; ++i) {
    const double z = (double)((sample[i] - moments.mean) / scale);
    const double cdf = .5 * erfc(-z / k_sqrt2);
    const double above = (double)(i + 1) / (double)n - cdf, below = cdf - (double)i / (double)n;
    /* std::max({distance, above, below}): the first largest. */
    if (distance < above) distance = above;
    if (distance < below) distance = below;
  }
  *out = distance;
  return DATAMUNGE_OK;
}

/** @brief Evaluates a polynomial with ascending coefficients by Horner's rule. */
static double polynomial(double x, const double* coefficients, size_t count) {
  double value = 0;
  while (count) value = value * x + coefficients[--count];
  return value;
}

/** @brief Positive half of Royston's antisymmetric unit-norm weights (n / 2 values) for n in 3..5000. */
static datamunge_status wilk_weights(size_t n, double* weights) {
  static const double edge_c[] = {0, .221157, -.147981, -2.07119, 4.434685, -2.706056};
  static const double next_c[] = {0, .042981, -.293762, -1.752461, 5.682633, -3.582633};
  const size_t count = n / 2;
  size_t i, adjusted;
  double norm, inner = 0.0, inverse, edge, next, old_norm, new_norm, scale;
  if (n == 3) {
    weights[0] = 1.0 / k_sqrt2;
    return DATAMUNGE_OK;
  }
  for (i = 0; i < count; ++i) {
    double q;
    DATAMUNGE_TRY(datamunge_random_normal_quantile(((double)i + .625) / ((double)n + .25), 0.0, 1.0, &q));
    weights[i] = -q;
  }
  for (i = 0; i < count; ++i) inner = inner + weights[i] * weights[i];
  norm = sqrt(2 * inner);
  for (i = 0; i < count; ++i) weights[i] /= norm;
  inverse = 1 / sqrt((double)n);
  edge = weights[0] + polynomial(inverse, edge_c, 6);
  next = weights[1] + polynomial(inverse, next_c, 6);
  adjusted = n > 5 ? 2 : 1;
  old_norm = weights[0] * weights[0] + (adjusted == 2 ? weights[1] * weights[1] : 0);
  new_norm = edge * edge + (adjusted == 2 ? next * next : 0);
  scale = sqrt((.5 - new_norm) / (.5 - old_norm));
  for (i = adjusted; i < count; ++i) weights[i] *= scale;
  weights[0] = edge;
  if (adjusted == 2) weights[1] = next;
  return DATAMUNGE_OK;
}

/** @brief Validates both binomial sample sizes without wrapping their sums. */
static datamunge_status binomial_sizes(size_t a, size_t b, size_t c, size_t d, size_t* n, size_t* m) {
  const size_t limit = 256;
  if (a > limit || b > limit || c > limit || d > limit || a + b + c + d > limit || a + c == 0 || b + d == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "unconditional exact test: need two nonempty samples with at most 256 total observations");
  *n = a + c;
  *m = b + d;
  return DATAMUNGE_OK;
}

/** @brief First largest element of @p v (std::max_element value). */
static long double max_of(const long double* v, size_t n) {
  long double largest = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (largest < v[i]) largest = v[i];
  return largest;
}

/** @brief Upper envelope of a Bernstein rejection polynomial over [0, 1] (de Casteljau subdivision,
 *         at most 4096 splits), clamped to [0, 1]. */
static datamunge_status maximize_rejection(const long double* coefficients, size_t size, long double* out) {
  /* Stack of pending coefficient vectors, each @p size long, plus two work vectors. */
  size_t capacity = 16, count = 1, subdivisions = 0, degree, j;
  long double *stack, *left, *right, *current, best, upper_bound = 0, upper, left_max, right_max, m, t;
  stack = (long double*)alloc_array(capacity, size * sizeof *stack);
  left = (long double*)alloc_array(size, 2 * sizeof *left);
  if (!stack || !left) {
    datamunge_free(stack);
    datamunge_free(left);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  right = left + size;
  memcpy(stack, coefficients, size * sizeof *stack);
  best = coefficients[0] < coefficients[size - 1] ? coefficients[size - 1] : coefficients[0];
  while (count) {
    current = stack + (count - 1) * size;
    upper = max_of(current, size);
    if (upper <= best * (1 + 1e-10L) || subdivisions >= 4096) {
      upper_bound = upper_bound < upper ? upper : upper_bound;
      --count;
      continue;
    }
    ++subdivisions;
    left[0] = current[0];
    right[size - 1] = current[size - 1];
    for (degree = size - 1; degree > 0; --degree) {
      for (j = 0; j < degree; ++j) current[j] = (current[j] + current[j + 1]) * .5L;
      left[size - degree] = current[0];
      right[degree - 1] = current[degree - 1];
    }
    best = best < left[size - 1] ? left[size - 1] : best;
    left_max = max_of(left, size);
    right_max = max_of(right, size);
    if (count + 1 > capacity) {
      long double* grown;
      if (capacity > SIZE_MAX / 2 / size / sizeof *stack) {
        grown = NULL;
      } else {
        grown = (long double*)datamunge_realloc(stack, 2 * capacity * size * sizeof *stack);
      }
      if (!grown) {
        datamunge_free(stack);
        datamunge_free(left);
        return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
      }
      stack = grown;
      capacity *= 2;
    }
    /* The popped slot takes the smaller half; the larger half is processed next. */
    memcpy(stack + (count - 1) * size, left_max > right_max ? right : left, size * sizeof *stack);
    memcpy(stack + count * size, left_max > right_max ? left : right, size * sizeof *stack);
    ++count;
  }
  datamunge_free(stack);
  datamunge_free(left);
  m = best < upper_bound ? upper_bound : best;
  t = m < 0.L ? 0.L : m;
  *out = 1.L < t ? 1.L : t;
  return DATAMUNGE_OK;
}

/** @brief Rejection rule of an unconditional test: sets @p reject for the success counts (i, j). */
typedef datamunge_status (*reject_fn)(void* user, size_t i, size_t j, int* reject);

/** @brief Maximum unconditional rejection probability over the common success probability. */
static datamunge_status unconditional_p(size_t n, size_t m, reject_fn reject, void* user, double* out) {
  long double *log_n, *log_m, *log_total, *coefficients, best = 0;
  size_t i, j;
  int r;
  datamunge_status st = DATAMUNGE_OK;
  log_n = (long double*)alloc_array(n + 1, sizeof *log_n);
  log_m = (long double*)alloc_array(m + 1, sizeof *log_m);
  log_total = (long double*)alloc_array(n + m + 1, sizeof *log_total);
  coefficients = (long double*)alloc_array(n + m + 1, sizeof *coefficients);
  if (!log_n || !log_m || !log_total || !coefficients) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (i = 0; i <= n; ++i) log_n[i] = datamunge_stats_detail_test_log_choose(n, i);
  for (i = 0; i <= m; ++i) log_m[i] = datamunge_stats_detail_test_log_choose(m, i);
  for (i = 0; i <= n + m; ++i) log_total[i] = datamunge_stats_detail_test_log_choose(n + m, i);
  for (i = 0; i <= n + m; ++i) coefficients[i] = 0;
  for (i = 0; i <= n; ++i)
    for (j = 0; j <= m; ++j) {
      st = reject(user, i, j, &r);
      if (st != DATAMUNGE_OK) goto done;
      if (r) coefficients[i + j] += expl(log_n[i] + log_m[j] - log_total[i + j]);
    }
  st = maximize_rejection(coefficients, n + m + 1, &best);
  if (st == DATAMUNGE_OK) *out = (double)best;
done:
  datamunge_free(log_n);
  datamunge_free(log_m);
  datamunge_free(log_total);
  datamunge_free(coefficients);
  return st;
}

/** @brief Next lexicographic permutation of @p a (returns 0 after the last, leaving @p a sorted). */
static int next_permutation(size_t* a, size_t n) {
  size_t i, j, t, lo, hi;
  if (n < 2) return 0;
  i = n - 1;
  while (i > 0 && !(a[i - 1] < a[i])) --i;
  if (i > 0) {
    j = n - 1;
    while (!(a[i - 1] < a[j])) --j;
    t = a[i - 1], a[i - 1] = a[j], a[j] = t;
  }
  for (lo = i, hi = n - 1; lo < hi; ++lo, --hi) t = a[lo], a[lo] = a[hi], a[hi] = t;
  return i > 0;
}

/** @brief Sum over groups of the squared centered group sums divided by the group sizes. */
static long double relabel_score(const double* values, const size_t* labels, size_t total, long double center,
                                 long double* sums, const datamunge_cvec_f64* groups, size_t k) {
  long double result = 0;
  size_t i, j;
  for (j = 0; j < k; ++j) sums[j] = 0.L;
  for (i = 0; i < total; ++i) sums[labels[i]] += values[i] - center;
  for (j = 0; j < k; ++j) result += sums[j] * sums[j] / (long double)groups[j].size;
  return result;
}

/** @brief Enumerates group-label assignments and compares centered sums of squares. */
static datamunge_status exact_groups(const datamunge_cvec_f64* groups, size_t k, size_t max_states, int ranks,
                                     datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  double *values = NULL, *ranked = NULL, ties = 0, statistic;
  size_t *labels = NULL, total = 0, offset = 0, g, i, visited = 0, extreme = 0;
  long double *sums = NULL, center, observed, n, correction;
  datamunge_status st = DATAMUNGE_OK;
  if (k < 2 || max_states == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "exact relabeling: need two or more groups and a positive work limit");
  for (g = 0; g < k; ++g) {
    if (groups[g].size > SIZE_MAX / sizeof(double) - total) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    total += groups[g].size;
  }
  values = (double*)alloc_array(total, sizeof *values);
  ranked = (double*)alloc_array(total, sizeof *ranked);
  labels = (size_t*)alloc_array(total, sizeof *labels);
  sums = (long double*)alloc_array(k, sizeof *sums);
  if (!values || !ranked || !labels || !sums) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (g = 0; g < k; ++g) {
    for (i = 0; i < groups[g].size; ++i) values[offset + i] = datamunge_cvec_f64_get(groups[g], i);
    st = datamunge_stats_detail_check_sample(values + offset, groups[g].size, 1);
    if (st != DATAMUNGE_OK) goto done;
    for (i = 0; i < groups[g].size; ++i) labels[offset + i] = g;
    offset += groups[g].size;
  }
  if (ranks) {
    double* swap;
    st = datamunge_stats_tie_correction_sum(values, total, &ties);
    if (st == DATAMUNGE_OK) st = datamunge_stats_rank_with_ties(values, total, ranked);
    if (st != DATAMUNGE_OK) goto done;
    swap = values, values = ranked, ranked = swap;
  }
  st = sample_mean(values, total, &center);
  if (st != DATAMUNGE_OK) goto done;
  observed = relabel_score(values, labels, total, center, sums, groups, k);
  if (!isfinite((double)observed)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact relabeling: statistic exceeds numeric range");
    goto done;
  }
  do {
    if (visited == max_states) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact relabeling: state limit exceeded");
      goto done;
    }
    ++visited;
    if (relabel_score(values, labels, total, center, sums, groups, k) >= observed * (1 - 1e-14L)) ++extreme;
  } while (next_permutation(labels, total));
  n = (long double)total;
  correction = 1 - ties / (n * (n * n - 1));
  statistic = ranks ? (correction > 0 ? (double)(12 * observed / (n * (n + 1) * correction)) : 0) : (double)observed;
  st = test_result(statistic, (double)extreme / (double)visited,
                   ranks ? "Exact Kruskal–Wallis permutation test" : "Exact permutation test for means", &result);
  if (st != DATAMUNGE_OK) goto done;
  result.parameter1 = (double)visited;
  replace(out, &result);
done:
  datamunge_free(values);
  datamunge_free(ranked);
  datamunge_free(labels);
  datamunge_free(sums);
  return st;
}

datamunge_status datamunge_stats_z_test_one_sample(const double* x, size_t n, double sigma, double mu,
                                                   datamunge_stats_Alternative alternative,
                                                   datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  long double mean, error = 0;
  double z, p;
  if (!isfinite(mu)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "z test: null mean must be finite");
  DATAMUNGE_TRY(sample_mean(x, n, &mean));
  DATAMUNGE_TRY(known_error(sigma, n, &error));
  z = (double)((mean - mu) / error);
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &p));
  DATAMUNGE_TRY(test_result(z, p, "One-sample z test", &result));
  result.estimate1 = (double)mean;
  result.alternative = alternative;
  replace(out, &result);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_z_test_two_sample(const double* x, size_t nx, const double* y, size_t ny,
                                                   double sigma_x, double sigma_y, double difference,
                                                   datamunge_stats_Alternative alternative,
                                                   datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  long double first, second = 0, error_x = 0, error_y = 0, se;
  double z, p;
  if (!isfinite(difference))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "z test: null difference must be finite");
  DATAMUNGE_TRY(sample_mean(x, nx, &first));
  DATAMUNGE_TRY(sample_mean(y, ny, &second));
  /* The C++ original evaluated the hypot arguments right to left (GCC). */
  DATAMUNGE_TRY(known_error(sigma_y, ny, &error_y));
  DATAMUNGE_TRY(known_error(sigma_x, nx, &error_x));
  se = hypotl(error_x, error_y);
  z = (double)((first - second - difference) / se);
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &p));
  DATAMUNGE_TRY(test_result(z, p, "Two-sample z test", &result));
  result.estimate1 = (double)first;
  result.estimate2 = (double)second;
  result.alternative = alternative;
  replace(out, &result);
  return DATAMUNGE_OK;
}

/** @brief Squared residual norm of the least squares fit of @p design to @p response. */
static datamunge_status rss(datamunge_cmat_f64 design, const double* response, long double* out) {
  double *coefficients, *residuals, norm = 0;
  size_t rank = 0;
  datamunge_status st;
  coefficients = (double*)alloc_array(design.cols, sizeof *coefficients);
  residuals = (double*)alloc_array(design.rows, sizeof *residuals);
  if (!coefficients || !residuals) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  } else {
    st = datamunge_linalg_least_squares_f64(design, datamunge_cvec_f64_of(response, design.rows),
                                            DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR, coefficients, residuals,
                                            &norm, &rank);
    if (st == DATAMUNGE_RUNTIME_ERROR || st == DATAMUNGE_OVERFLOW || st == DATAMUNGE_UNDERFLOW_ERROR)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Chow test: rank-deficient design");
    if (st == DATAMUNGE_OK) *out = (long double)norm * norm;
  }
  datamunge_free(coefficients);
  datamunge_free(residuals);
  return st;
}

datamunge_status datamunge_stats_chow_test(datamunge_cmat_f64 x, const double* y, size_t ny, datamunge_cmat_f64 z,
                                           const double* w, size_t nw, datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  const size_t p = x.cols;
  size_t rows, i, j, df;
  double *pooled = NULL, *responses = NULL, f, survival;
  long double first, second = 0, separate, shared = 0, excess;
  datamunge_status st;
  if (!p || p != z.cols || x.rows < p || z.rows < p || x.rows != ny || z.rows != nw || (x.rows == p && z.rows == p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Chow test: incompatible designs or no residual degrees of freedom");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(w, nw, 1));
  if (x.rows > SIZE_MAX - z.rows) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  rows = x.rows + z.rows;
  pooled = (double*)(p <= SIZE_MAX / rows ? alloc_array(rows * p, sizeof *pooled) : NULL);
  responses = (double*)alloc_array(rows, sizeof *responses);
  if (!pooled || !responses) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (i = 0; i < rows; ++i)
    for (j = 0; j < p; ++j) {
      const double value = i < x.rows ? datamunge_cmat_f64_get(x, i, j) : datamunge_cmat_f64_get(z, i - x.rows, j);
      if (!isfinite(value)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Chow test: design must be finite");
        goto done;
      }
      pooled[i * p + j] = value;
    }
  memcpy(responses, y, ny * sizeof *y);
  memcpy(responses + ny, w, nw * sizeof *w);
  st = rss(x, y, &first);
  if (st == DATAMUNGE_OK) st = rss(z, w, &second);
  if (st == DATAMUNGE_OK) st = rss(datamunge_cmat_f64_of(pooled, rows, p), responses, &shared);
  if (st != DATAMUNGE_OK) goto done;
  separate = first + second;
  if (!(separate > 0) || !isfinite(shared) || !isfinite(separate)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "Chow test: unrestricted residual variance must be finite and positive");
    goto done;
  }
  df = (x.rows - p) + (z.rows - p);
  excess = shared - separate;
  excess = 0.L < excess ? excess : 0.L;
  f = (double)((excess / (long double)p) / (separate / (long double)df));
  st = datamunge_stats_detail_f_test_survival(f, (double)p, (double)df, &survival);
  if (st == DATAMUNGE_OK) st = test_result(f, survival, "Chow test", &result);
  if (st != DATAMUNGE_OK) goto done;
  result.parameter1 = (double)p;
  result.parameter2 = (double)df;
  replace(out, &result);
done:
  datamunge_free(pooled);
  datamunge_free(responses);
  return st;
}

datamunge_status datamunge_stats_multinomial_test(const size_t* observed, size_t n_observed,
                                                  const double* probabilities, size_t n_probabilities,
                                                  size_t max_states, datamunge_stats_HypothesisTestResult* out) {
  static const char method[] = "Exact multinomial goodness-of-fit test";
  datamunge_stats_HypothesisTestResult result;
  size_t n = 0, j, state, positive = 0, *counts = NULL;
  long double sum = 0, *log_p = NULL, log_factor, log_observed, tail = 0;
  int impossible = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (n_observed != n_probabilities || n_observed == 0 || !max_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multinomial test: mismatched counts and probabilities or invalid state limit");
  for (j = 0; j < n_observed; ++j) {
    const double p = probabilities[j];
    if (!(p >= 0 && p <= 1) || observed[j] > SIZE_MAX - n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial test: invalid probability or count overflow");
    sum += p;
    n += observed[j];
    impossible |= p == 0 && observed[j] > 0;
  }
  if (!n || fabsl(sum - 1) > 1e-12L)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multinomial test: need positive count total and probabilities summing to one");
  if (impossible) {
    DATAMUNGE_TRY(test_result(0, 0, method, &result));
    replace(out, &result);
    return DATAMUNGE_OK;
  }
  log_p = (long double*)alloc_array(n_probabilities, sizeof *log_p);
  if (!log_p) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  for (j = 0; j < n_probabilities; ++j)
    if (probabilities[j] > 0) log_p[positive++] = logl(probabilities[j] / sum);
  if (positive == 1) {
    st = test_result(1, 1, method, &result);
    if (st == DATAMUNGE_OK) replace(out, &result);
    goto done;
  }
  if (n >= max_states) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "multinomial test: state limit exceeded");
    goto done;
  }
  counts = (size_t*)alloc_array(positive, sizeof *counts);
  if (!counts) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  log_factor = lgammal((long double)n + 1);
  log_observed = log_factor;
  for (j = 0; j < n_observed; ++j)
    if (observed[j])
      log_observed += (long double)observed[j] * logl(probabilities[j] / sum) - lgammal((long double)observed[j] + 1);
  for (j = 0; j < positive; ++j) counts[j] = 0;
  counts[positive - 1] = n;
  for (state = 0;; ++state) {
    long double log_mass = log_factor;
    size_t remaining;
    if (state == max_states) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "multinomial test: state limit exceeded");
      goto done;
    }
    for (j = 0; j < positive; ++j)
      log_mass += (long double)counts[j] * log_p[j] - lgammal((long double)counts[j] + 1);
    if (log_mass <= log_observed + 1e-10L) tail += expl(log_mass);
    j = positive - 1;
    while (j > 0 && !counts[j]) --j;
    if (j == 0) break;
    remaining = counts[j] - 1;
    counts[j] = 0;
    ++counts[j - 1];
    counts[positive - 1] = remaining;
  }
  st = test_result((double)expl(log_observed), (double)(tail < 1.L ? tail : 1.L), method, &result);
  if (st == DATAMUNGE_OK) replace(out, &result);
done:
  datamunge_free(log_p);
  datamunge_free(counts);
  return st;
}

/** @brief Barnard's pooled score state. */
typedef struct barnard_state {
  size_t n, m;                             /**< Sample sizes. */
  datamunge_stats_Alternative alternative; /**< Tail. */
  long double observed;                    /**< Ordered observed score. */
} barnard_state;

/** @brief Pooled-variance score of the success counts (@p i, @p j). */
static long double barnard_score(size_t i, size_t j, size_t n, size_t m) {
  long double p;
  if (i + j == 0 || i + j == n + m) return 0.L;
  p = (long double)(i + j) / (long double)(n + m);
  return ((long double)i / (long double)n - (long double)j / (long double)m) /
         sqrtl(p * (1 - p) * (1.L / (long double)n + 1.L / (long double)m));
}

/** @brief Orders a score along the tail (|s|, -s or s). */
static long double barnard_order(datamunge_stats_Alternative alternative, long double s) {
  return alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED ? fabsl(s)
                                                              : (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS ? -s : s);
}

/** @brief Barnard rejection rule. */
static datamunge_status barnard_reject(void* user, size_t i, size_t j, int* reject) {
  const barnard_state* s = (const barnard_state*)user;
  *reject = barnard_order(s->alternative, barnard_score(i, j, s->n, s->m)) >=
            barnard_order(s->alternative, s->observed) - 1e-14L;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_barnard_exact_test(size_t a, size_t b, size_t c, size_t d,
                                                    datamunge_stats_Alternative alternative,
                                                    datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  barnard_state state;
  double p;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(binomial_sizes(a, b, c, d, &state.n, &state.m));
  state.alternative = alternative;
  state.observed = barnard_score(a, b, state.n, state.m);
  DATAMUNGE_TRY(unconditional_p(state.n, state.m, barnard_reject, &state, &p));
  DATAMUNGE_TRY(test_result((double)state.observed, p, "Barnard unconditional exact test (pooled score)", &result));
  result.alternative = alternative;
  replace(out, &result);
  return DATAMUNGE_OK;
}

/** @brief One-sided Fisher p-value of [[a, b], [c, d]]. */
static datamunge_status fisher_p(size_t a, size_t b, size_t c, size_t d, datamunge_stats_Alternative side,
                                 double* p) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_fisher_exact_test_2x2(a, b, c, d, side, &r));
  *p = r.p_value;
  datamunge_stats_HypothesisTestResult_clear(&r);
  return DATAMUNGE_OK;
}

/** @brief Boschloo state of one side. */
typedef struct boschloo_state {
  size_t n, m;                      /**< Sample sizes. */
  datamunge_stats_Alternative side; /**< One-sided tail. */
  double observed;                  /**< Observed Fisher p-value. */
} boschloo_state;

/** @brief Boschloo rejection rule (Fisher p-value at most the observed one). */
static datamunge_status boschloo_reject(void* user, size_t i, size_t j, int* reject) {
  const boschloo_state* s = (const boschloo_state*)user;
  double p;
  DATAMUNGE_TRY(fisher_p(i, j, s->n - i, s->m - j, s->side, &p));
  *reject = p <= s->observed * (1 + 1e-12);
  return DATAMUNGE_OK;
}

/** @brief One-sided Boschloo p-value and observed Fisher p-value. */
static datamunge_status boschloo_one_sided(size_t a, size_t b, size_t c, size_t d, size_t n, size_t m,
                                           datamunge_stats_Alternative side, double* p, double* observed) {
  boschloo_state state;
  state.n = n, state.m = m, state.side = side;
  DATAMUNGE_TRY(fisher_p(a, b, c, d, side, &state.observed));
  DATAMUNGE_TRY(unconditional_p(n, m, boschloo_reject, &state, p));
  *observed = state.observed;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_boschloo_exact_test(size_t a, size_t b, size_t c, size_t d,
                                                     datamunge_stats_Alternative alternative,
                                                     datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  size_t n = 0, m = 0;
  double p, statistic, other_p, other_statistic;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(binomial_sizes(a, b, c, d, &n, &m));
  DATAMUNGE_TRY(boschloo_one_sided(a, b, c, d, n, m,
                                   alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER
                                       ? DATAMUNGE_STATS_ALTERNATIVE_GREATER
                                       : DATAMUNGE_STATS_ALTERNATIVE_LESS,
                                   &p, &statistic));
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    DATAMUNGE_TRY(
        boschloo_one_sided(a, b, c, d, n, m, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &other_p, &other_statistic));
    if (other_p < p) {
      p = other_p;
      statistic = other_statistic;
    }
    p = 2 * p < 1.0 ? 2 * p : 1.0;
  }
  DATAMUNGE_TRY(test_result(statistic, p, "Boschloo unconditional exact test", &result));
  result.alternative = alternative;
  replace(out, &result);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_shapiro_wilk_test(const double* x, size_t n,
                                                   datamunge_stats_HypothesisTestResult* out) {
  static const double mu_small[] = {.544, -.39978, .025054, -6.714e-4};
  static const double sigma_small[] = {1.3822, -.77857, .062767, -.0020322};
  static const double mu_large[] = {-1.5861, -.31082, -.083751, .0038915};
  static const double sigma_large[] = {-.4803, -.082676, .0030302};
  datamunge_stats_HypothesisTestResult result;
  datamunge_stats_TestMoments moments;
  double *sorted, *weights, deficit, w, size, p = 1;
  long double contrast = 0, norm = 0, length, ratio, t;
  size_t i, count;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 3));
  if (n > 5000) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shapiro–Wilk test: at most 5000 observations");
  sorted = (double*)alloc_array(n, 2 * sizeof *sorted);
  weights = (double*)alloc_array(n / 2, sizeof *weights);
  if (!sorted || !weights) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  memcpy(sorted, x, n * sizeof *x);
  sort_values(sorted, sorted + n, n);
  st = datamunge_stats_detail_test_moments(sorted, n, &moments);
  if (st != DATAMUNGE_OK) goto done;
  if (!(moments.variance > 0) || !isfinite(moments.variance)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shapiro–Wilk test: sample must have finite positive variance");
    goto done;
  }
  st = wilk_weights(n, weights);
  if (st != DATAMUNGE_OK) goto done;
  count = n / 2;
  for (i = 0; i < count; ++i) {
    contrast += weights[i] * ((long double)sorted[n - 1 - i] - sorted[i]);
    norm += 2.L * weights[i] * weights[i];
  }
  length = sqrtl(norm * moments.variance * (long double)(n - 1));
  ratio = (length - contrast) / length * (1 + contrast / length);
  t = ratio < 0.L ? 0.L : ratio;
  deficit = (double)(1.L < t ? 1.L : t);
  w = 1 - deficit;
  size = (double)n;
  if (size == 3) {
    const double v = 6 / k_pi * (asin(sqrt(w)) - k_pi / 3);
    const double c = v < 0.0 ? 0.0 : v;
    p = 1.0 < c ? 1.0 : c;
  } else if (size <= 11) {
    const double shifted = -2.273 + .459 * size - log(deficit);
    const double mu = polynomial(size, mu_small, 4);
    const double sigma = exp(polynomial(size, sigma_small, 4));
    p = 0;
    if (shifted > 0) {
      st = datamunge_stats_detail_normal_test_p((-log(shifted) - mu) / sigma, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &p);
      if (st != DATAMUNGE_OK) goto done;
    }
  } else {
    const double log_n = log(size);
    const double mu = polynomial(log_n, mu_large, 4);
    const double sigma = exp(polynomial(log_n, sigma_large, 3));
    st = datamunge_stats_detail_normal_test_p((log(deficit) - mu) / sigma, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &p);
    if (st != DATAMUNGE_OK) goto done;
  }
  st = test_result(w, p, "Shapiro–Wilk normality test", &result);
  if (st == DATAMUNGE_OK) replace(out, &result);
done:
  datamunge_free(sorted);
  datamunge_free(weights);
  return st;
}

datamunge_status datamunge_stats_lilliefors_test(const double* x, size_t n, size_t draws, uint64_t seed,
                                                 datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  double *copy, observed, distance;
  size_t extreme = 1, j, i;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 4));
  if (!draws || draws == SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lilliefors test: invalid simulation count");
  copy = (double*)alloc_array(n, 2 * sizeof *copy);
  if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  memcpy(copy, x, n * sizeof *x);
  st = fitted_normal_distance(copy, copy + n, n, &observed);
  if (st != DATAMUNGE_OK) goto done;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  for (j = 0; j < draws; ++j) {
    for (i = 0; i < n; ++i) {
      st = datamunge_random_normal(&source, &copy[i]);
      if (st != DATAMUNGE_OK) goto done;
    }
    st = fitted_normal_distance(copy, copy + n, n, &distance);
    if (st != DATAMUNGE_OK) goto done;
    if (distance >= observed) ++extreme;
  }
  st = test_result(observed, (double)extreme / (double)(draws + 1), "Lilliefors normality test (Monte Carlo)",
                   &result);
  if (st != DATAMUNGE_OK) goto done;
  result.parameter1 = (double)draws;
  replace(out, &result);
done:
  datamunge_free(copy);
  return st;
}

datamunge_status datamunge_stats_permutation_test_exact(const datamunge_cvec_f64* groups, size_t k, size_t max_states,
                                                        datamunge_stats_HypothesisTestResult* out) {
  return exact_groups(groups, k, max_states, 0, out);
}

datamunge_status datamunge_stats_kruskal_wallis_test_exact(const datamunge_cvec_f64* groups, size_t k,
                                                           size_t max_states,
                                                           datamunge_stats_HypothesisTestResult* out) {
  return exact_groups(groups, k, max_states, 1, out);
}

/** @brief Fisher-Freeman-Halton enumeration state. */
typedef struct fisher_table {
  const size_t* rows;               /**< Nonzero row totals. */
  size_t n_rows;                    /**< Their count. */
  size_t* columns;                  /**< Remaining nonzero column totals. */
  size_t n_columns;                 /**< Their count. */
  const long double* log_factorial; /**< log(i!) for i <= total. */
  long double numerator;            /**< Log of the product of margin factorials over total!. */
  long double observed_denominator; /**< Sum of log(cell!) of the observed table. */
  long double tail;                 /**< Accumulated tail probability. */
  size_t states, max_states;        /**< Visited tables and the limit. */
} fisher_table;

/** @brief Fills cell (@p i, @p j) with every feasible count and recurses (row-major). */
static datamunge_status fisher_enumerate(fisher_table* t, size_t i, size_t j, size_t row_left,
                                         long double denominator) {
  size_t later_capacity = 0, lower, upper, count, c;
  if (i == t->n_rows - 1) {
    if (t->states == t->max_states)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fisher exact test: state limit exceeded");
    ++t->states;
    for (c = 0; c < t->n_columns; ++c) denominator += t->log_factorial[t->columns[c]];
    if (denominator >= t->observed_denominator - 1e-10L) t->tail += expl(t->numerator - denominator);
    return DATAMUNGE_OK;
  }
  for (c = j + 1; c < t->n_columns; ++c) later_capacity = later_capacity + t->columns[c];
  lower = row_left > later_capacity ? row_left - later_capacity : 0;
  upper = t->columns[j] < row_left ? t->columns[j] : row_left;
  for (count = lower; count <= upper; ++count) {
    datamunge_status st;
    t->columns[j] -= count;
    if (j + 1 == t->n_columns)
      st = fisher_enumerate(t, i + 1, 0, t->rows[i + 1], denominator + t->log_factorial[count]);
    else
      st = fisher_enumerate(t, i, j + 1, row_left - count, denominator + t->log_factorial[count]);
    t->columns[j] += count;
    if (st != DATAMUNGE_OK) return st;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fisher_exact_test_table(const datamunge_cvec_sz* table, size_t n_rows,
                                                         size_t max_states,
                                                         datamunge_stats_HypothesisTestResult* out) {
  static const char method[] = "Fisher–Freeman–Halton exact test";
  datamunge_stats_HypothesisTestResult result;
  fisher_table t;
  size_t *rows = NULL, *columns = NULL, n_columns, n_nonzero_rows = 0, kept = 0, total = 0, r, j;
  long double* log_factorial = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n_rows == 0 || table[0].size == 0 || !max_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fisher exact test: invalid table or state limit");
  n_columns = table[0].size;
  rows = (size_t*)alloc_array(n_rows, sizeof *rows);
  columns = (size_t*)alloc_array(n_columns, sizeof *columns);
  if (!rows || !columns) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (j = 0; j < n_columns; ++j) columns[j] = 0;
  t.observed_denominator = 0;
  for (r = 0; r < n_rows; ++r) {
    size_t row_total = 0;
    if (table[r].size != n_columns) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fisher exact test: ragged table");
      goto done;
    }
    for (j = 0; j < n_columns; ++j) {
      const size_t count = datamunge_cvec_sz_get(table[r], j);
      if (count > 256 - total) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fisher exact test: at most 256 observations");
        goto done;
      }
      total += count;
      row_total += count;
      columns[j] += count;
      t.observed_denominator += lgammal((long double)count + 1);
    }
    if (row_total) rows[n_nonzero_rows++] = row_total;
  }
  for (j = 0; j < n_columns; ++j)
    if (columns[j] != 0) columns[kept++] = columns[j];
  n_columns = kept;
  if (n_nonzero_rows < 2 || n_columns < 2) {
    st = test_result(1, 1, method, &result);
    if (st == DATAMUNGE_OK) replace(out, &result);
    goto done;
  }
  if (n_nonzero_rows > 64 / n_columns) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fisher exact test: at most 64 nonempty-margin cells");
    goto done;
  }
  log_factorial = (long double*)alloc_array(total + 1, sizeof *log_factorial);
  if (!log_factorial) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (j = 0; j <= total; ++j) log_factorial[j] = lgammal((long double)j + 1);
  t.rows = rows;
  t.n_rows = n_nonzero_rows;
  t.columns = columns;
  t.n_columns = n_columns;
  t.log_factorial = log_factorial;
  t.numerator = -log_factorial[total];
  for (r = 0; r < n_nonzero_rows; ++r) t.numerator += log_factorial[rows[r]];
  for (j = 0; j < n_columns; ++j) t.numerator += log_factorial[columns[j]];
  t.tail = 0;
  t.states = 0;
  t.max_states = max_states;
  st = fisher_enumerate(&t, 0, 0, rows[0], 0);
  if (st == DATAMUNGE_OK)
    st = test_result((double)expl(t.numerator - t.observed_denominator), (double)(t.tail < 1.L ? t.tail : 1.L),
                     method, &result);
  if (st != DATAMUNGE_OK) goto done;
  result.parameter1 = (double)t.states;
  replace(out, &result);
done:
  datamunge_free(rows);
  datamunge_free(columns);
  datamunge_free(log_factorial);
  return st;
}
