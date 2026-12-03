/** @file bootstrap.c
 *  @brief Bootstrap summaries and resampling (bootstrap.h).
 *
 *  The default engine replaces std::uniform_int_distribution with datamunge_random_uniform_u64()
 *  over MT19937-64. Replicates are sorted with a merge sort. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/bootstrap.h>
#include <float.h>
#include <math.h>
#include <string.h>

datamunge_stats_BootstrapOptions datamunge_stats_BootstrapOptions_default(void) {
  datamunge_stats_BootstrapOptions o = {2000, 0.95, 42};
  return o;
}

datamunge_status datamunge_stats_BootstrapOptions_validate(const datamunge_stats_BootstrapOptions* o) {
  if (!(o->confidence_level > 0 && o->confidence_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap: confidence_level must be in (0,1)");
  if (o->num_resamples == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap: num_resamples must be >=1");
  return DATAMUNGE_OK;
}

void datamunge_stats_BootstrapResult_free(datamunge_stats_BootstrapResult* result) {
  if (!result) return;
  datamunge_free(result->replicates);
  result->replicates      = NULL;
  result->replicate_count = 0;
}

void datamunge_stats_StudentizedBootstrapResult_free(datamunge_stats_StudentizedBootstrapResult* result) {
  if (!result) return;
  datamunge_free(result->pivots);
  result->pivots      = NULL;
  result->pivot_count = 0;
}

/** @brief Rejects a nonfinite statistic. */
static datamunge_status bs_finite(double value) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Bootstrap: statistic must be finite");
  return DATAMUNGE_OK;
}

/** @brief Narrows @p value to a finite double. */
static datamunge_status bs_checked(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > (long double)DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Bootstrap: summary exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Incremental long double mean of a nonempty sequence. */
static long double bs_centred_mean(const double* values, size_t n) {
  long double mean  = 0;
  size_t      count = 0, i;
  for (i = 0; i < n; ++i) mean += ((long double)values[i] - mean) / (long double)++count;
  return mean;
}

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double bs_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief R type-7 quantile of a nonempty sorted sequence. */
static double bs_quantile(const double* values, size_t n, double p) {
  const double h  = (double)(n - 1) * p;
  const size_t lo = (size_t)floor(h);
  if (lo + 1 >= n) return values[n - 1];
  return bs_lerp(values[lo], values[lo + 1], h - (double)lo);
}

/** @brief Ascending merge sort of @p v (n values) using @p tmp. */
static void bs_sort(double* v, double* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

/** @brief A sorted, library-allocated copy of @p values. */
static datamunge_status bs_sorted_copy(const double* values, size_t n, double** out) {
  double* v   = (double*)datamunge_alloc(n * sizeof(double));
  double* tmp = (double*)datamunge_alloc(n * sizeof(double));
  if (!v || !tmp) {
    datamunge_free(v);
    datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Bootstrap: out of memory");
  }
  memcpy(v, values, n * sizeof(double));
  bs_sort(v, tmp, n);
  datamunge_free(tmp);
  *out = v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_bootstrap_summary(double estimate, const double* replicates, size_t count,
                                                   const double* jackknife, size_t jackknife_count,
                                                   double confidence_level, datamunge_stats_BootstrapResult* out) {
  datamunge_stats_BootstrapResult r;
  datamunge_status                status = DATAMUNGE_OK;
  double *                        sorted = NULL, alpha, z_lo = 0, z_hi, q_lo, q_hi;
  long double                     mean, squared = 0, theta, centre;
  size_t                          i, less = 0;

  memset(&r, 0, sizeof r);
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap: replicates must not be empty");
  if (!(confidence_level > 0 && confidence_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap: confidence level must be in (0,1)");
  DATAMUNGE_TRY(bs_finite(estimate));
  for (i = 0; i < count; ++i) DATAMUNGE_TRY(bs_finite(replicates[i]));
  for (i = 0; i < jackknife_count; ++i) DATAMUNGE_TRY(bs_finite(jackknife[i]));
  r.estimate         = estimate;
  r.confidence_level = confidence_level;
  r.replicates       = (double*)datamunge_alloc(count * sizeof(double));
  if (!r.replicates) return datamunge_error(DATAMUNGE_NO_MEMORY, "Bootstrap: out of memory");
  memcpy(r.replicates, replicates, count * sizeof(double));
  r.replicate_count = count;

#define BS_TRY(expr)                                                                                                 \
  do {                                                                                                               \
    status = (expr);                                                                                                 \
    if (status != DATAMUNGE_OK) goto fail;                                                                           \
  } while (0)
  mean = bs_centred_mean(replicates, count);
  for (i = 0; i < count; ++i) {
    const long double d = (long double)replicates[i] - mean;
    squared += d * d;
  }
  BS_TRY(bs_checked(mean - (long double)estimate, &r.bias));
  if (count > 1) BS_TRY(bs_checked(sqrtl(squared / (long double)(count - 1)), &r.standard_error));
  else r.standard_error = 0;
  /* Symmetry avoids rounding 1 - alpha/2 to exactly one at the largest valid confidence level. */
  alpha = 1 - confidence_level;
  BS_TRY(datamunge_random_normal_quantile(alpha / 2, 0.0, 1.0, &z_lo));
  z_hi = -z_lo;
  BS_TRY(bs_sorted_copy(replicates, count, &sorted));
  q_lo                     = bs_quantile(sorted, count, alpha / 2);
  q_hi                     = bs_quantile(sorted, count, 1 - alpha / 2);
  r.percentile_interval[0] = q_lo;
  r.percentile_interval[1] = q_hi;
  theta                    = estimate;
  centre                   = theta - r.bias;
  BS_TRY(bs_checked(theta + (theta - q_hi), &r.basic_interval[0]));
  BS_TRY(bs_checked(theta + (theta - q_lo), &r.basic_interval[1]));
  BS_TRY(bs_checked(centre + (long double)z_lo * r.standard_error, &r.normal_interval[0]));
  BS_TRY(bs_checked(centre + (long double)z_hi * r.standard_error, &r.normal_interval[1]));
  r.bca_interval[0] = q_lo;
  r.bca_interval[1] = q_hi;
  for (i = 0; i < count; ++i)
    if (replicates[i] < estimate) ++less;
  if (less > 0 && less < count && jackknife_count >= 2) {
    double      z0 = 0, acceleration, p1, p2;
    long double jack_mean = bs_centred_mean(jackknife, jackknife_count), scale = 0, numerator = 0,
                denominator = 0;
    const double zs[2]       = {z_lo, z_hi};
    double       ps[2];
    int          s;
    BS_TRY(datamunge_random_normal_quantile((double)less / (double)count, 0.0, 1.0, &z0));
    for (i = 0; i < jackknife_count; ++i) {
      const long double d = fabsl(jack_mean - jackknife[i]);
      if (scale < d) scale = d;
    }
    if (scale > 0)
      for (i = 0; i < jackknife_count; ++i) {
        const long double d = (jack_mean - jackknife[i]) / scale;
        numerator += d * d * d;
        denominator += d * d;
      }
    acceleration = denominator > 0 ? (double)(numerator / (6 * powl(denominator, 1.5L))) : 0;
    for (s = 0; s < 2; ++s) {
      const double denom = 1 - acceleration * (z0 + zs[s]);
      if (!(denom > 1e-12)) ps[s] = NAN;
      else BS_TRY(datamunge_random_normal_cdf(z0 + (z0 + zs[s]) / denom, 0.0, 1.0, &ps[s]));
    }
    p1 = ps[0];
    p2 = ps[1];
    if (isfinite(p1) && isfinite(p2) && p1 <= p2) {
      r.bca_interval[0] = bs_quantile(sorted, count, p1);
      r.bca_interval[1] = bs_quantile(sorted, count, p2);
    }
  }
#undef BS_TRY
  datamunge_free(sorted);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(sorted);
  datamunge_free(r.replicates);
  return status;
}

/** @brief Index picker: the default engine's or the caller's Source. */
static datamunge_status bs_pick(datamunge_random_Source* source, size_t n, size_t* out) {
  uint64_t v = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 0, (uint64_t)(n - 1), &v));
  *out = (size_t)v;
  return DATAMUNGE_OK;
}

/** @brief Replicates, leave-one-out values and the summary over @p source. */
static datamunge_status bs_run(const datamunge_stats_BootstrapOptions* options, const double* sample, size_t n,
                               datamunge_stats_SampleStatistic statistic, void* userdata,
                               datamunge_random_Source* source, datamunge_stats_BootstrapResult* out) {
  const size_t     B = options->num_resamples;
  double *         replicates = NULL, *resample = NULL, *loo = NULL, *minus = NULL, estimate = 0;
  size_t           b, i, j, less = 0, loo_count = 0;
  datamunge_status status;
  DATAMUNGE_TRY(statistic(sample, n, &estimate, userdata));
  DATAMUNGE_TRY(bs_finite(estimate));
  replicates = (double*)datamunge_alloc((B ? B : 1) * sizeof(double));
  resample   = (double*)datamunge_alloc(n * sizeof(double));
  if (!replicates || !resample) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Bootstrap: out of memory");
    goto done;
  }
  for (b = 0; b < B; ++b) {
    for (j = 0; j < n; ++j) {
      size_t k = 0;
      status   = bs_pick(source, n, &k);
      if (status != DATAMUNGE_OK) goto done;
      resample[j] = sample[k];
    }
    status = statistic(resample, n, &replicates[b], userdata);
    if (status == DATAMUNGE_OK) status = bs_finite(replicates[b]);
    if (status != DATAMUNGE_OK) goto done;
  }
  for (b = 0; b < B; ++b)
    if (replicates[b] < estimate) ++less;
  if (n > 1 && less > 0 && less < B) {
    loo   = (double*)datamunge_alloc(n * sizeof(double));
    minus = (double*)datamunge_alloc((n - 1) * sizeof(double));
    if (!loo || !minus) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "Bootstrap: out of memory");
      goto done;
    }
    for (i = 0; i < n; ++i) {
      size_t at = 0;
      for (j = 0; j < n; ++j)
        if (j != i) minus[at++] = sample[j];
      status = statistic(minus, n - 1, &loo[i], userdata);
      if (status == DATAMUNGE_OK) status = bs_finite(loo[i]);
      if (status != DATAMUNGE_OK) goto done;
    }
    loo_count = n;
  }
  status = datamunge_stats_bootstrap_summary(estimate, replicates, B, loo, loo_count, options->confidence_level, out);
done:
  datamunge_free(replicates);
  datamunge_free(resample);
  datamunge_free(loo);
  datamunge_free(minus);
  return status;
}

datamunge_status datamunge_stats_Bootstrap_run(const datamunge_stats_BootstrapOptions* options, const double* sample,
                                               size_t n, datamunge_stats_SampleStatistic statistic, void* userdata,
                                               datamunge_stats_BootstrapResult* out) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            source;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap::run: sample must not be empty");
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  return bs_run(options, sample, n, statistic, userdata, &source, out);
}

datamunge_status datamunge_stats_Bootstrap_run_with_source(const datamunge_stats_BootstrapOptions* options,
                                                           const double* sample, size_t n,
                                                           datamunge_stats_SampleStatistic statistic, void* userdata,
                                                           datamunge_random_Source*         source,
                                                           datamunge_stats_BootstrapResult* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap::run: sample must not be empty");
  return bs_run(options, sample, n, statistic, userdata, source, out);
}

datamunge_status datamunge_stats_Bootstrap_run_studentized(const datamunge_stats_BootstrapOptions* options,
                                                           const double* sample, size_t n,
                                                           datamunge_stats_SampleStatistic statistic,
                                                           void* statistic_userdata,
                                                           datamunge_stats_SampleStatistic standard_error,
                                                           void* standard_error_userdata,
                                                           datamunge_stats_StudentizedBootstrapResult* out) {
  datamunge_random_MersenneTwister64         engine;
  datamunge_random_Source                    source;
  datamunge_stats_StudentizedBootstrapResult r;
  datamunge_status                           status = DATAMUNGE_OK;
  double *                                   resample = NULL, *sorted = NULL, tail;
  long double                                scale;
  size_t                                     b, j;

  memset(&r, 0, sizeof r);
  if (n == 0 || options->num_resamples < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bootstrap-t: need a nonempty sample and at least two resamples");
  DATAMUNGE_TRY(statistic(sample, n, &r.estimate, statistic_userdata));
  DATAMUNGE_TRY(bs_finite(r.estimate));
  DATAMUNGE_TRY(standard_error(sample, n, &r.standard_error, standard_error_userdata));
  if (!(r.standard_error > 0) || !isfinite(r.standard_error))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Bootstrap-t: original standard error must be positive and finite");
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  source   = datamunge_random_MersenneTwister64_source(&engine);
  resample = (double*)datamunge_alloc(n * sizeof(double));
  r.pivots = (double*)datamunge_alloc(options->num_resamples * sizeof(double));
  if (!resample || !r.pivots) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Bootstrap-t: out of memory");
    goto fail;
  }
#define BS_TRY(expr)                                                                                                 \
  do {                                                                                                               \
    status = (expr);                                                                                                 \
    if (status != DATAMUNGE_OK) goto fail;                                                                           \
  } while (0)
  for (b = 0; b < options->num_resamples; ++b) {
    double estimate = 0, se = 0;
    for (j = 0; j < n; ++j) {
      size_t k = 0;
      BS_TRY(bs_pick(&source, n, &k));
      resample[j] = sample[k];
    }
    BS_TRY(statistic(resample, n, &estimate, statistic_userdata));
    BS_TRY(bs_finite(estimate));
    BS_TRY(standard_error(resample, n, &se, standard_error_userdata));
    if (!isfinite(se) || se < 0) {
      status = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                               "Bootstrap-t: replicate standard error must be nonnegative and finite");
      goto fail;
    }
    if (se == 0) {
      ++r.discarded;
      continue;
    }
    BS_TRY(bs_checked(((long double)estimate - r.estimate) / se, &r.pivots[r.pivot_count]));
    ++r.pivot_count;
  }
  if (r.pivot_count < 2) {
    status = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Bootstrap-t: fewer than two retained pivots");
    goto fail;
  }
  BS_TRY(bs_sorted_copy(r.pivots, r.pivot_count, &sorted));
  tail  = (1 - options->confidence_level) / 2;
  scale = r.standard_error;
  BS_TRY(bs_checked(r.estimate - scale * bs_quantile(sorted, r.pivot_count, 1 - tail), &r.interval[0]));
  BS_TRY(bs_checked(r.estimate - scale * bs_quantile(sorted, r.pivot_count, tail), &r.interval[1]));
#undef BS_TRY
  datamunge_free(resample);
  datamunge_free(sorted);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(resample);
  datamunge_free(sorted);
  datamunge_free(r.pivots);
  return status;
}
