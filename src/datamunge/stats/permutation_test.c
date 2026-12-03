/** @file permutation_test.c
 *  @brief Monte Carlo two-sample permutation test (Fisher-Yates relabelings over MT19937-64).
 */
#include <datamunge/stats/permutation_test.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_stats_PermutationTestOptions datamunge_stats_permutation_test_options_default(void) {
  datamunge_stats_PermutationTestOptions o;
  o.num_permutations = 5000;
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  o.seed = 42;
  return o;
}

void datamunge_stats_PermutationTestResult_free(datamunge_stats_PermutationTestResult* r) {
  if (!r) return;
  datamunge_free(r->null_distribution);
  memset(r, 0, sizeof *r);
}

void datamunge_stats_PermutationTrace_free(datamunge_stats_PermutationTrace* t) {
  if (!t) return;
  datamunge_stats_PermutationTestResult_free(&t->result);
  datamunge_free(t->first_groups);
  datamunge_free(t->statistics);
  datamunge_free(t->extreme);
  memset(t, 0, sizeof *t);
}

/** @brief Summation-order mean with a finite long double fallback on overflow.
 *  @param v Values.
 *  @param n Count.
 *  @param out Receives the mean (0 for none).
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW. */
static datamunge_status mean(const double* v, size_t n, double* out) {
  if (n == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) acc = acc + v[i];
  const double ordinary = acc / (double)n;
  if (isfinite(ordinary)) {
    *out = ordinary;
    return DATAMUNGE_OK;
  }
  long double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += (long double)v[i] / (long double)n;
  const double wide = (double)sum;
  if (!isfinite(wide)) return datamunge_error(DATAMUNGE_OVERFLOW, "permutation mean overflow");
  *out = wide;
  return DATAMUNGE_OK;
}

/** @brief Evaluates the statistic (callback, or mean difference when NULL).
 *  @return DATAMUNGE_OK, the callback's status or DATAMUNGE_OVERFLOW. */
static datamunge_status evaluate(datamunge_stats_TwoSampleStatistic statistic, void* user, const double* a, size_t na,
                                 const double* b, size_t nb, double* out) {
  if (statistic) return statistic(a, na, b, nb, user, out);
  double ma = 0, mb = 0;
  DATAMUNGE_TRY(mean(a, na, &ma));
  DATAMUNGE_TRY(mean(b, nb, &mb));
  *out = ma - mb;
  return DATAMUNGE_OK;
}

/** @brief Shared kernel with optional draw capture.
 *  @return DATAMUNGE_OK or an error (nothing is left allocated on failure). */
static datamunge_status kernel(const double* x, size_t nx, const double* y, size_t ny,
                               datamunge_stats_TwoSampleStatistic statistic, void* user,
                               const datamunge_stats_PermutationTestOptions* options, bool capture, size_t cap,
                               datamunge_stats_PermutationTrace* trace) {
  const size_t B = options->num_permutations;
  if (nx == 0 || ny == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation_test_two_sample: both samples must be non-empty");
  if (B == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation_test_two_sample: num_permutations must be >= 1");
  if (B == SIZE_MAX || ny > SIZE_MAX - nx) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "permutation count range");
  if (options->alternative != DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED &&
      options->alternative != DATAMUNGE_STATS_ALTERNATIVE_GREATER && options->alternative != DATAMUNGE_STATS_ALTERNATIVE_LESS)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation alternative");
  for (size_t i = 0; i < nx; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation finite samples required");
  for (size_t i = 0; i < ny; ++i)
    if (!isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation finite samples required");
  if (capture && (nx == SIZE_MAX || B > SIZE_MAX / (nx + 1) || (cap && B * (nx + 1) > cap)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "permutation history policy");

  double observed = 0.0;
  DATAMUNGE_TRY(evaluate(statistic, user, x, nx, y, ny, &observed));
  if (!isfinite(observed)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation nonfinite observed statistic");
  if (B > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::_M_default_append");

  const size_t n = nx + ny;
  datamunge_status s = DATAMUNGE_OK;
  datamunge_stats_PermutationTrace t;
  memset(&t, 0, sizeof t);
  double* pool = (double*)datamunge_calloc(2 * n, sizeof(double)); /* pool, then gx | gy */
  size_t* ids = (size_t*)datamunge_calloc(n, sizeof(size_t));
  t.result.null_distribution = (double*)datamunge_calloc(B, sizeof(double));
  if (capture) {
    t.first_groups = (size_t*)datamunge_calloc(B * nx, sizeof(size_t));
    t.statistics = (double*)datamunge_calloc(B, sizeof(double));
    t.extreme = (bool*)datamunge_calloc(B, sizeof(bool));
  }
  if (!pool || !ids || !t.result.null_distribution ||
      (capture && (!t.first_groups || !t.statistics || !t.extreme))) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "permutation_test_two_sample: out of memory");
    goto done;
  }
  memcpy(pool, x, nx * sizeof(double));
  memcpy(pool + nx, y, ny * sizeof(double));
  double* gx = pool + n;
  double* gy = pool + n + nx;
  for (size_t i = 0; i < n; ++i) ids[i] = i;

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  t.result.observed = observed;
  t.result.num_permutations = B;
  size_t extreme = 0;
  for (size_t b = 0; b < B; ++b) {
    for (size_t i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
      uint64_t pick = 0;
      if ((s = datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick)) != DATAMUNGE_OK) goto done;
      const size_t tmp = ids[i - 1];
      ids[i - 1] = ids[(size_t)pick];
      ids[(size_t)pick] = tmp;
    }
    for (size_t i = 0; i < nx; ++i) gx[i] = pool[ids[i]];
    for (size_t i = 0; i < ny; ++i) gy[i] = pool[ids[nx + i]];
    double stat = 0.0;
    if ((s = evaluate(statistic, user, gx, nx, gy, ny, &stat)) != DATAMUNGE_OK) goto done;
    if (!isfinite(stat)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation nonfinite sampled statistic");
      goto done;
    }
    t.result.null_distribution[b] = stat;
    const size_t before = extreme;
    switch (options->alternative) {
      case DATAMUNGE_STATS_ALTERNATIVE_GREATER: extreme += (stat >= observed); break;
      case DATAMUNGE_STATS_ALTERNATIVE_LESS: extreme += (stat <= observed); break;
      case DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED:
      default: extreme += (fabs(stat) >= fabs(observed)); break;
    }
    if (capture) {
      memcpy(t.first_groups + b * nx, ids, nx * sizeof(size_t));
      t.statistics[b] = stat;
      t.extreme[b] = extreme != before;
    }
  }
  if (capture) {
    t.draw_count = B;
    t.group_size = nx;
  }

  /* Monte Carlo p-value with the +1 correction (never returns exactly 0). */
  datamunge_stats_PermutationTestResult* r = &t.result;
  r->p_value = (double)(1 + extreme) / (double)(B + 1);
  if ((s = mean(r->null_distribution, B, &r->null_mean)) != DATAMUNGE_OK) goto done;
  double ss = 0.0;
  for (size_t i = 0; i < B; ++i) ss += (r->null_distribution[i] - r->null_mean) * (r->null_distribution[i] - r->null_mean);
  r->null_sd = B > 1 ? sqrt(ss / (double)(B - 1)) : 0.0;
  if (!isfinite(r->null_sd)) {
    long double ss_wide = 0;
    for (size_t i = 0; i < B; ++i) {
      const long double d = (long double)r->null_distribution[i] - r->null_mean;
      ss_wide += d * d;
    }
    r->null_sd = B > 1 ? (double)sqrtl(ss_wide / (B - 1)) : 0;
    if (!isfinite(r->null_sd)) {
      s = datamunge_error(DATAMUNGE_OVERFLOW, "permutation null SD overflow");
      goto done;
    }
  }
done:
  datamunge_free(pool);
  datamunge_free(ids);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_PermutationTrace_free(&t);
    return s;
  }
  *trace = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_permutation_test_two_sample(const double* x, size_t nx, const double* y, size_t ny,
                                                            datamunge_stats_TwoSampleStatistic statistic, void* user,
                                                            const datamunge_stats_PermutationTestOptions* options,
                                                            datamunge_stats_PermutationTestResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_stats_PermutationTrace t;
  DATAMUNGE_TRY(kernel(x, nx, y, ny, statistic, user, options, false, 0, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_permutation_test_trace(const double* x, size_t nx, const double* y, size_t ny,
                                                       datamunge_stats_TwoSampleStatistic statistic, void* user,
                                                       const datamunge_stats_PermutationTestOptions* options,
                                                       size_t max_entries, datamunge_stats_PermutationTrace* out) {
  memset(out, 0, sizeof *out);
  return kernel(x, nx, y, ny, statistic, user, options, true, max_entries, out);
}
