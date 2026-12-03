/** @file u_statistic.c
 *  @brief Subset averaging, projection diagnostics and exact two-point U-statistic laws
 *         (see u_statistic.h).
 */
#include <datamunge/stats/u_statistic.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Greatest common divisor (gcd(0, b) = b). */
static size_t gcd_size(size_t a, size_t b) {
  while (b) {
    const size_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/** @brief Exact C(n, k) with cancellation before multiplication; overflow is an error. */
static datamunge_status choose_count(size_t n, size_t k, size_t* out) {
  if (n - k < k) k = n - k;
  size_t count = 1;
  for (size_t i = 1; i <= k; ++i) {
    size_t a = n - k + i, b = i;
    const size_t g1 = gcd_size(a, b);
    a /= g1;
    b /= g1;
    const size_t g2 = gcd_size(count, b);
    count /= g2;
    b /= g2;
    if (count > SIZE_MAX / a)
      return datamunge_error(DATAMUNGE_OVERFLOW, "UStatistic: complete term count exceeds size_t; use max_terms");
    count *= a;
  }
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief log C(n, k) in long double. */
static long double log_choose(size_t n, size_t k) {
  return lgammal((long double)n + 1) - lgammal((long double)k + 1) - lgammal((long double)(n - k) + 1);
}

/** @brief Evaluates the kernel and rejects non-finite values. */
static datamunge_status finite_kernel(datamunge_stats_SymmetricKernel kernel, void* user, const double* tuple,
                                      size_t m, double* out) {
  double value = 0.0;
  datamunge_status st = kernel(tuple, m, &value, user);
  if (st != DATAMUNGE_OK) return st;
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: kernel values must be finite");
  *out = value;
  return DATAMUNGE_OK;
}

void datamunge_stats_UStatisticAnalysis_free(datamunge_stats_UStatisticAnalysis* a) {
  if (!a) return;
  datamunge_free(a->inclusions);
  datamunge_free(a->conditional_mean);
  datamunge_free(a->leave_one_out);
  datamunge_free(a->pseudo_value);
  datamunge_free(a->term_indices);
  datamunge_free(a->term_values);
  datamunge_free(a->term_kernel);
  memset(a, 0, sizeof *a);
}

void datamunge_stats_UStatisticLaw_free(datamunge_stats_UStatisticLaw* law) {
  if (!law) return;
  datamunge_free(law->high_count);
  datamunge_free(law->probability);
  datamunge_free(law->estimate);
  memset(law, 0, sizeof *law);
}

datamunge_status datamunge_stats_UStatistic_init(datamunge_stats_UStatistic* u, size_t degree,
                                                 datamunge_stats_UStatisticOptions options) {
  if (!degree) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: degree must be >= 1");
  u->degree = degree;
  u->options = options;
  return DATAMUNGE_OK;
}

/** @brief Running state of one evaluation. */
typedef struct UState {
  const double* sample;
  size_t m;
  datamunge_stats_SymmetricKernel kernel;
  void* user;
  double* tuple;
  long double* g_sum;
  size_t* g_count;
  long double mean, m2;
  size_t evaluated;
  int record;
  size_t capacity; /* recorded-term capacity */
  datamunge_stats_UStatisticAnalysis* out;
} UState;

/** @brief Grows a recorded-term buffer to hold @p count doubles. */
static int grow(double** buffer, size_t count) {
  if (count > SIZE_MAX / sizeof(double)) return 0;
  double* p = (double*)datamunge_realloc(*buffer, count * sizeof(double));
  if (!p) return 0;
  *buffer = p;
  return 1;
}

/** @brief Accumulates one kernel value and its inclusion sums. */
static datamunge_status accumulate(UState* s, const size_t* indices) {
  const size_t m = s->m;
  for (size_t j = 0; j < m; ++j) s->tuple[j] = s->sample[indices[j]];
  double h = 0.0;
  datamunge_status st = finite_kernel(s->kernel, s->user, s->tuple, m, &h);
  if (st != DATAMUNGE_OK) return st;
  ++s->evaluated;
  const long double delta = h - s->mean;
  s->mean += delta / s->evaluated;
  s->m2 += delta * (h - s->mean);
  for (size_t j = 0; j < m; ++j) {
    s->g_sum[indices[j]] += h;
    ++s->g_count[indices[j]];
  }
  if (s->record) {
    datamunge_stats_UStatisticAnalysis* a = s->out;
    const size_t k = a->term_count;
    if (k == s->capacity) {
      const size_t cap = s->capacity ? 2 * s->capacity : 16;
      if (cap > SIZE_MAX / (m ? m : 1) || !grow(&a->term_indices, cap * m) || !grow(&a->term_values, cap * m) ||
          !grow(&a->term_kernel, cap))
        return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      s->capacity = cap;
    }
    for (size_t j = 0; j < m; ++j) {
      a->term_indices[k * m + j] = (double)indices[j];
      a->term_values[k * m + j] = s->tuple[j];
    }
    a->term_kernel[k] = h;
    a->term_count = k + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_UStatistic_analyze(const datamunge_stats_UStatistic* u, const double* sample,
                                                    size_t n, datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                    int record_terms, datamunge_stats_UStatisticAnalysis* out) {
  memset(out, 0, sizeof *out);
  const size_t m = u->degree;
  if (m > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: degree must not exceed sample size");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(sample[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: sample values must be finite");
  if (!kernel) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: kernel must not be null");
  const int complete = u->options.max_terms == 0;
  size_t total = u->options.max_terms;
  datamunge_status st = DATAMUNGE_OK;
  if (complete && (st = choose_count(n, m, &total)) != DATAMUNGE_OK) return st;
  datamunge_stats_UStatisticResult* r = &out->result;
  r->degree = m;
  r->complete = complete;
  r->num_terms = total;
  out->n = n;
  const size_t nn = n ? n : 1;
  UState s;
  memset(&s, 0, sizeof s);
  s.sample = sample;
  s.m = m;
  s.kernel = kernel;
  s.user = userdata;
  s.record = record_terms;
  s.out = out;
  s.g_sum = (long double*)datamunge_alloc(nn * sizeof(long double));
  s.g_count = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  s.tuple = (double*)datamunge_alloc(m * sizeof(double));
  size_t* combo = (size_t*)datamunge_alloc(m * sizeof(size_t));
  size_t* indices = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  out->inclusions = (double*)datamunge_alloc(nn * sizeof(double));
  out->conditional_mean = (double*)datamunge_alloc(nn * sizeof(double));
  out->leave_one_out = (double*)datamunge_alloc(nn * sizeof(double));
  out->pseudo_value = (double*)datamunge_alloc(nn * sizeof(double));
  if (!s.g_sum || !s.g_count || !s.tuple || !combo || !indices || !out->inclusions || !out->conditional_mean ||
      !out->leave_one_out || !out->pseudo_value) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    s.g_sum[i] = 0.0L;
    s.g_count[i] = 0;
  }
  s.mean = 0.0L;
  s.m2 = 0.0L;
  if (complete) {
    for (size_t j = 0; j < m; ++j) combo[j] = j;
    for (size_t term = 0; term < total; ++term) {
      if ((st = accumulate(&s, combo)) != DATAMUNGE_OK) goto done;
      if (term == total - 1) break;
      size_t i = m;
      while (i > 0 && combo[i - 1] == n - m + i - 1) --i;
      ++combo[i - 1];
      for (size_t j = i; j < m; ++j) combo[j] = combo[j - 1] + 1;
    }
  } else {
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, u->options.seed);
    datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
    for (size_t i = 0; i < n; ++i) indices[i] = i;
    for (size_t term = 0; term < total; ++term) {
      for (size_t j = 0; j < m; ++j) {
        uint64_t pick = 0;
        if ((st = datamunge_random_uniform_u64(&rng, j, n - 1, &pick)) != DATAMUNGE_OK) goto done;
        const size_t t = indices[j];
        indices[j] = indices[pick];
        indices[pick] = t;
        combo[j] = indices[j];
      }
      if ((st = accumulate(&s, combo)) != DATAMUNGE_OK) goto done;
    }
  }
  {
    const long double mean = s.mean;
    r->estimate = (double)mean;
    const double nan = NAN;
    long double ss = 0.0L, jackknife_ss = 0.0L;
    size_t covered = 0;
    for (size_t i = 0; i < n; ++i) {
      out->inclusions[i] = (double)s.g_count[i];
      const long double gi = s.g_count[i] ? s.g_sum[i] / s.g_count[i] : nan;
      out->conditional_mean[i] = (double)gi;
      if (s.g_count[i]) {
        const long double delta = gi - mean;
        ss += delta * delta;
        ++covered;
      }
      if (complete && n > m) {
        const long double deleted = mean + (long double)m / (n - m) * (mean - gi);
        out->leave_one_out[i] = (double)deleted;
        out->pseudo_value[i] = (double)(mean + (n - 1) * (mean - deleted));
        jackknife_ss += (deleted - mean) * (deleted - mean);
      } else {
        out->leave_one_out[i] = nan;
        out->pseudo_value[i] = nan;
      }
    }
    r->zeta1 = covered > 1 ? (double)(ss / (covered - 1)) : 0.0;
    r->variance = (double)m * m / n * r->zeta1;
    r->standard_error = sqrt(0.0 < r->variance ? r->variance : 0.0); /* std::max(0.0, v) */
    out->kernel_variance = complete ? (double)(s.m2 / total) : total > 1 ? (double)(s.m2 / (total - 1)) : nan;
    out->monte_carlo_variance = complete ? 0.0 : out->kernel_variance / total;
    out->jackknife_variance = nan;
    if (complete && n > m) out->jackknife_variance = (double)((n - 1) * jackknife_ss / n);
  }
done:
  datamunge_free(s.g_sum);
  datamunge_free(s.g_count);
  datamunge_free(s.tuple);
  datamunge_free(combo);
  datamunge_free(indices);
  if (st != DATAMUNGE_OK) datamunge_stats_UStatisticAnalysis_free(out);
  return st;
}

void datamunge_stats_u_statistic_summary(const datamunge_stats_UStatisticResult* result, const double* inclusions,
                                         size_t n, double kernel_variance, double monte_carlo_variance,
                                         double jackknife_variance, double* out) {
  size_t covered = 0;
  for (size_t i = 0; i < n; ++i) covered += inclusions[i] > 0;
  out[0] = (double)n;
  out[1] = (double)result->degree;
  out[2] = (double)result->num_terms;
  out[3] = result->complete ? 1.0 : 0.0;
  out[4] = (double)covered;
  out[5] = result->estimate;
  out[6] = result->standard_error;
  out[7] = sqrt(jackknife_variance);
  out[8] = sqrt(monte_carlo_variance);
  out[9] = kernel_variance;
}

datamunge_status datamunge_stats_UStatistic_incomplete_path(const datamunge_stats_UStatistic* u,
                                                            const double* sample, size_t n,
                                                            datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                            const size_t* budgets, size_t nbudgets,
                                                            size_t repetitions, double* out) {
  int has_zero = 0;
  for (size_t b = 0; b < nbudgets; ++b) has_zero |= budgets[b] == 0;
  if (!nbudgets || !repetitions || has_zero)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "UStatistic::incomplete_path: positive budgets and repetitions required");
  datamunge_stats_UStatistic complete_u;
  const datamunge_stats_UStatisticOptions defaults = {0, 42};
  datamunge_status st = datamunge_stats_UStatistic_init(&complete_u, u->degree, defaults);
  if (st != DATAMUNGE_OK) return st;
  datamunge_stats_UStatisticAnalysis reference;
  if ((st = datamunge_stats_UStatistic_analyze(&complete_u, sample, n, kernel, userdata, 0, &reference)) !=
      DATAMUNGE_OK)
    return st;
  const double ref_estimate = reference.result.estimate, ref_kernel_variance = reference.kernel_variance;
  datamunge_stats_UStatisticAnalysis_free(&reference);
  for (size_t b = 0; b < nbudgets; ++b) {
    const size_t budget = budgets[b];
    long double sum = 0.0L, ss = 0.0L, mc = 0.0L;
    for (size_t r = 0; r < repetitions; ++r) {
      datamunge_stats_UStatistic fu;
      const datamunge_stats_UStatisticOptions opts = {budget, u->options.seed + r};
      if ((st = datamunge_stats_UStatistic_init(&fu, u->degree, opts)) != DATAMUNGE_OK) return st;
      datamunge_stats_UStatisticAnalysis fit;
      if ((st = datamunge_stats_UStatistic_analyze(&fu, sample, n, kernel, userdata, 0, &fit)) != DATAMUNGE_OK)
        return st;
      const long double error = (long double)fit.result.estimate - ref_estimate;
      sum += fit.result.estimate;
      ss += error * error;
      mc += fit.monte_carlo_variance;
      datamunge_stats_UStatisticAnalysis_free(&fit);
    }
    const double average = (double)(sum / repetitions);
    out[0 * nbudgets + b] = (double)budget;
    out[1 * nbudgets + b] = (double)repetitions;
    out[2 * nbudgets + b] = ref_estimate;
    out[3 * nbudgets + b] = average;
    out[4 * nbudgets + b] = average - ref_estimate;
    out[5 * nbudgets + b] = (double)sqrtl(ss / repetitions);
    out[6 * nbudgets + b] = sqrt(ref_kernel_variance / budget);
    out[7 * nbudgets + b] = (double)(mc / repetitions);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_UStatistic_two_point_law(const datamunge_stats_UStatistic* u, size_t n, double low,
                                                          double high, double p,
                                                          datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                          datamunge_stats_UStatisticLaw* out) {
  memset(out, 0, sizeof *out);
  if (n < u->degree || n == SIZE_MAX || !isfinite(low) || !isfinite(high) || low == high || !isfinite(p) || p < 0 ||
      p > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic::two_point_law: invalid population or sample size");
  if (!kernel) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UStatistic: kernel must not be null");
  const size_t m = u->degree;
  datamunge_status st = DATAMUNGE_OK;
  double* h = (double*)datamunge_alloc((m + 1) * sizeof(double));
  double* tuple = (double*)datamunge_alloc(m * sizeof(double));
  if (!h || !tuple) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  for (size_t j = 0; j < m; ++j) tuple[j] = low;
  for (size_t j = 0; j <= m; ++j) {
    if (j) tuple[j - 1] = high;
    if ((st = finite_kernel(kernel, userdata, tuple, m, &h[j])) != DATAMUNGE_OK) goto done;
  }
  out->sample_size = n;
  {
    long double target = 0.0L, g_low = 0.0L, g_high = 0.0L;
    for (size_t j = 0; j <= m; ++j) {
      double w = 0.0;
      if ((st = datamunge_random_binomial_pdf(j, m, p, &w)) != DATAMUNGE_OK) goto done;
      target += w * (long double)h[j];
    }
    for (size_t j = 0; j < m; ++j) {
      double w = 0.0;
      if ((st = datamunge_random_binomial_pdf(j, m - 1, p, &w)) != DATAMUNGE_OK) goto done;
      g_low += w * (long double)h[j];
      g_high += w * (long double)h[j + 1];
    }
    out->target = (double)target;
    out->first_order_variance =
        (double)((long double)m * m / n * p * (1 - p) * (g_high - g_low) * (g_high - g_low));
    const long double denominator = log_choose(n, m);
    const size_t rows = n + 1;
    if (rows > SIZE_MAX / sizeof(double)) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto done;
    }
    out->rows = rows;
    out->high_count = (double*)datamunge_alloc(rows * sizeof(double));
    out->probability = (double*)datamunge_alloc(rows * sizeof(double));
    out->estimate = (double*)datamunge_alloc(rows * sizeof(double));
    if (!out->high_count || !out->probability || !out->estimate) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto done;
    }
    long double mass = 0.0L, mean = 0.0L;
    for (size_t k = 0; k <= n; ++k) {
      const size_t lower = m > n - k ? m - (n - k) : 0, upper = k < m ? k : m;
      long double weighted = 0.0L, weight = 0.0L;
      for (size_t j = lower; j <= upper; ++j) {
        const long double w = expl(log_choose(k, j) + log_choose(n - k, m - j) - denominator);
        weighted += w * h[j];
        weight += w;
      }
      double probability = 0.0;
      if ((st = datamunge_random_binomial_pdf(k, n, p, &probability)) != DATAMUNGE_OK) goto done;
      const double estimate = (double)(weighted / weight);
      out->high_count[k] = (double)k;
      out->probability[k] = probability;
      out->estimate[k] = estimate;
      mass += probability;
      mean += (long double)probability * estimate;
    }
    mean /= mass;
    out->mean = (double)mean;
    long double variance = 0.0L;
    for (size_t k = 0; k <= n; ++k) {
      out->probability[k] = (double)(out->probability[k] / mass);
      const long double error = out->estimate[k] - mean;
      variance += out->probability[k] * error * error;
    }
    out->variance = (double)variance;
  }
done:
  datamunge_free(h);
  datamunge_free(tuple);
  if (st != DATAMUNGE_OK) datamunge_stats_UStatisticLaw_free(out);
  return st;
}
