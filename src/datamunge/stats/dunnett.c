/** @file dunnett.c
 *  @brief Dunnett statistics, single-step p-values and the Illinois search for the critical value. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/dunnett.h>

#include <math.h>
#include <stdint.h>

datamunge_stats_DunnettOptions datamunge_stats_DunnettOptions_default(void) {
  datamunge_stats_DunnettOptions o;
  o.control = 0;
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  o.conf_level = .95;
  o.integration.abs_tol = 1e-5;
  o.integration.max_points = 2000000;
  o.integration.shifts = 12;
  o.integration.seed = 1;
  return o;
}

/** @brief State of the acceptance-region probability. */
typedef struct Inside {
  size_t m;
  int two_sided;
  double df;
  const double* correlation;
  double* lo;
  double* hi;
  const double* zero;
  const datamunge_stats_MvnProbabilityOptions* integration;
  double* integration_error;
} Inside;

/** @brief P(all statistics inside the acceptance region bounded by x). */
static datamunge_status inside(const Inside* s, double x, double* out) {
  datamunge_stats_MvnProbability p = {0, 0, 0, 0};
  size_t i;
  for (i = 0; i < s->m; ++i) {
    s->lo[i] = s->two_sided ? -x : -INFINITY;
    s->hi[i] = x;
  }
  DATAMUNGE_TRY(datamunge_stats_mvt_rectangle_probability(s->lo, s->m, s->hi, s->m, s->zero, s->m,
                                                          datamunge_cmat_f64_of(s->correlation, s->m, s->m), s->df,
                                                          s->integration, &p));
  if (*s->integration_error < p.error) *s->integration_error = p.error;
  *out = p.value;
  return DATAMUNGE_OK;
}

/** @brief Everything after the validated moments (scratch owned by the caller). */
static datamunge_status run(const double* mean, const double* size, size_t k, const datamunge_stats_DunnettOptions* o,
                            double* scratch, datamunge_stats_DunnettComparison* comparisons,
                            datamunge_stats_DunnettResult* result) {
  const size_t c = o->control, m = k - 1;
  const datamunge_stats_Alternative alt = o->alternative;
  size_t* treatments = (size_t*)(scratch + m * m + 3 * m);
  double* correlation = scratch;
  Inside s;
  size_t g, a, b, t = 0;
  double lo = 0, hi = 2, f_lo = 0, f_hi = 0, x, v = 0;
  int side = 0, it;
  for (g = 0; g < k; ++g)
    if (g != c) treatments[t++] = g;
  for (a = 0; a < m; ++a)
    for (b = 0; b < m; ++b) {
      if (a != b) {
        const double na = size[treatments[a]], nb = size[treatments[b]], n0 = size[c];
        correlation[a * m + b] = sqrt(na * nb / ((na + n0) * (nb + n0)));
      } else {
        correlation[a * m + b] = 1.0;
      }
    }
  s.m = m;
  s.two_sided = alt == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  s.df = result->df;
  s.correlation = correlation;
  s.lo = scratch + m * m;
  s.hi = s.lo + m;
  s.zero = s.hi + m;
  for (a = 0; a < m; ++a) s.hi[m + a] = 0.0;
  s.integration = &o->integration;
  s.integration_error = &result->integration_error;
  for (t = 0; t < m; ++t) {
    datamunge_stats_DunnettComparison* cmp = &comparisons[t];
    double bound, p;
    g = treatments[t];
    cmp->treatment = g;
    cmp->estimate = mean[g] - mean[c];
    cmp->std_error = result->pooled_sd * sqrt(1 / size[g] + 1 / size[c]);
    cmp->statistic = cmp->estimate / cmp->std_error;
    cmp->conf_low = cmp->conf_high = 0;
    bound = alt == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED ? fabs(cmp->statistic)
            : alt == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? cmp->statistic
                                                         : -cmp->statistic;
    DATAMUNGE_TRY(inside(&s, bound, &v));
    p = 1 - v;
    p = p < 0.0 ? 0.0 : p;
    cmp->p_value = 1.0 < p ? 1.0 : p;
  }
  /* Illinois false position on inside(x) - conf_level. */
  DATAMUNGE_TRY(inside(&s, lo, &v));
  f_lo = v - o->conf_level;
  DATAMUNGE_TRY(inside(&s, hi, &v));
  f_hi = v - o->conf_level;
  while (f_hi < 0) {
    lo = hi;
    f_lo = f_hi;
    hi *= 2;
    DATAMUNGE_TRY(inside(&s, hi, &v));
    f_hi = v - o->conf_level;
  }
  x = hi;
  for (it = 0; it < 100 && hi - lo > 1e-9; ++it) {
    double fx;
    x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
    DATAMUNGE_TRY(inside(&s, x, &v));
    fx = v - o->conf_level;
    if (fabs(fx) < 1e-12) break;
    if ((fx < 0) == (f_lo < 0)) {
      lo = x;
      f_lo = fx;
      if (side == -1) f_hi /= 2;
      side = -1;
    } else {
      hi = x;
      f_hi = fx;
      if (side == 1) f_lo /= 2;
      side = 1;
    }
  }
  result->critical_value = x;
  for (t = 0; t < m; ++t) {
    datamunge_stats_DunnettComparison* cmp = &comparisons[t];
    const double half = result->critical_value * cmp->std_error;
    cmp->conf_low = alt == DATAMUNGE_STATS_ALTERNATIVE_LESS ? -INFINITY : cmp->estimate - half;
    cmp->conf_high = alt == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? INFINITY : cmp->estimate + half;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_dunnett_test(const double* const* groups, const size_t* sizes, size_t k,
                                              const datamunge_stats_DunnettOptions* options,
                                              datamunge_stats_DunnettComparison* comparisons,
                                              datamunge_stats_DunnettResult* out) {
  const datamunge_stats_DunnettOptions defaults = datamunge_stats_DunnettOptions_default();
  const datamunge_stats_DunnettOptions* o = options ? options : &defaults;
  datamunge_stats_DunnettResult result = {0, 0, 0, 0};
  double *mean, *size, *scratch, ss = 0, total = 0;
  size_t g, i, m, scratch_bytes;
  datamunge_status status;
  const datamunge_stats_Alternative alt = o->alternative;
  if (k < 2 || o->control >= k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "dunnett_test: need at least two groups and a valid control index");
  if (!(o->conf_level > 0 && o->conf_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunnett_test: conf_level must be in (0, 1)");
  if (alt != DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED && alt != DATAMUNGE_STATS_ALTERNATIVE_LESS &&
      alt != DATAMUNGE_STATS_ALTERNATIVE_GREATER)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunnett_test: invalid alternative");
  m = k - 1;
  if (k > SIZE_MAX / (2 * sizeof(double)) || m > SIZE_MAX / sizeof(double) / (m + 4))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dunnett_test: out of memory");
  mean = (double*)datamunge_alloc(2 * k * sizeof(double));
  if (!mean) return datamunge_error(DATAMUNGE_NO_MEMORY, "dunnett_test: out of memory");
  size = mean + k;
  for (g = 0; g < k; ++g) {
    int finite = sizes[g] != 0;
    for (i = 0; finite && i < sizes[g]; ++i) finite = isfinite(groups[g][i]);
    if (!finite) {
      datamunge_free(mean);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunnett_test: every group must be nonempty and finite");
    }
    size[g] = (double)sizes[g];
    mean[g] = 0;
    for (i = 0; i < sizes[g]; ++i) mean[g] += groups[g][i] / size[g];
    for (i = 0; i < sizes[g]; ++i) ss += (groups[g][i] - mean[g]) * (groups[g][i] - mean[g]);
    total += size[g];
  }
  result.df = total - (double)k;
  if (result.df < 1) {
    datamunge_free(mean);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunnett_test: need at least one error degree of freedom");
  }
  result.pooled_sd = sqrt(ss / result.df);
  if (!(result.pooled_sd > 0)) {
    datamunge_free(mean);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunnett_test: pooled variance is zero");
  }
  /* correlation m*m, lo/hi/zero 3m doubles, then m treatment indices */
  scratch_bytes = (m * m + 3 * m) * sizeof(double) + m * sizeof(size_t);
  scratch = (double*)datamunge_alloc(scratch_bytes);
  if (!scratch) {
    datamunge_free(mean);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dunnett_test: out of memory");
  }
  status = run(mean, size, k, o, scratch, comparisons, &result);
  datamunge_free(scratch);
  datamunge_free(mean);
  if (status != DATAMUNGE_OK) return status;
  *out = result;
  return DATAMUNGE_OK;
}
