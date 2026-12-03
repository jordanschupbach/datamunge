/** @file changepoint.c
 *  @brief Cumulative-sum segment costs, penalty rules, the pruned optimal-partitioning recursion
 *         and the CROPS penalty path. */
#include <datamunge/stats/changepoint.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#define CP_PI 3.141592653589793

/* Cumulative sums of x, x^2 and (x - mu)^2 with a leading zero. */
typedef struct cp_sums {
  const double* s1;
  const double* s2;
  const double* s3;
} cp_sums;

/* Cost of the segment (a, b] (R's mll_* and mbic_* functions). */
static double segment_cost(const cp_sums* sums, size_t a, size_t b, const datamunge_stats_PeltOptions* options,
                           int mbic) {
  const double x = sums->s1[b] - sums->s1[a], x2 = sums->s2[b] - sums->s2[a], m = (double)(b - a);
  double c = 0;
  switch (options->cost) {
  case DATAMUNGE_STATS_CHANGE_NORMAL_MEAN: c = (x2 - x * x / m) / options->noise_variance; break;
  case DATAMUNGE_STATS_CHANGE_NORMAL_VARIANCE: {
    double x3 = sums->s3[b] - sums->s3[a];
    if (x3 <= 0) x3 = 1e-11;
    c = m * (log(2 * CP_PI) + log(x3 / m) + 1);
    break;
  }
  case DATAMUNGE_STATS_CHANGE_NORMAL_MEAN_VARIANCE: {
    double sigsq = (x2 - x * x / m) / m;
    if (sigsq <= 0) sigsq = 1e-11;
    c = m * (log(2 * CP_PI) + log(sigsq) + 1);
    break;
  }
  case DATAMUNGE_STATS_CHANGE_POISSON:
    /* R returns 0 for an all-zero segment, without the MBIC length term. */
    if (x == 0) return 0;
    c = 2 * x * (log(m) - log(x));
    break;
  case DATAMUNGE_STATS_CHANGE_EXPONENTIAL: c = 2 * m * (log(x) - log(m)); break;
  }
  return mbic ? c + log(m) : c;
}

datamunge_stats_PeltOptions datamunge_stats_pelt_options_default(void) {
  datamunge_stats_PeltOptions o;
  o.cost = DATAMUNGE_STATS_CHANGE_NORMAL_MEAN;
  o.penalty = DATAMUNGE_STATS_PENALTY_MBIC;
  o.penalty_value = 0;
  o.min_segment_length = 0;
  o.noise_variance = 1;
  o.has_known_mean = 0;
  o.known_mean = 0;
  return o;
}

void datamunge_stats_ChangepointResult_free(datamunge_stats_ChangepointResult* r) {
  if (!r) return;
  datamunge_free(r->changepoints);
  datamunge_free(r->means);
  datamunge_free(r->variances);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

datamunge_status datamunge_stats_pelt_changepoints(const double* x, size_t n, const datamunge_stats_PeltOptions* options,
                                                   datamunge_stats_ChangepointResult* out) {
  memset(out, 0, sizeof *out);
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pelt_changepoints: series is empty");
  for (size_t i = 0; i < n; ++i) {
    const double v = x[i];
    if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pelt_changepoints: values must be finite");
    if (options->cost == DATAMUNGE_STATS_CHANGE_POISSON && (v < 0 || v != floor(v)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "pelt_changepoints: Poisson cost needs nonnegative integer counts");
    if (options->cost == DATAMUNGE_STATS_CHANGE_EXPONENTIAL && !(v > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pelt_changepoints: exponential cost needs positive values");
  }
  if (!(options->noise_variance > 0) || !isfinite(options->noise_variance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pelt_changepoints: noise variance must be positive");
  const int variance_cost = options->cost == DATAMUNGE_STATS_CHANGE_NORMAL_VARIANCE ||
                            options->cost == DATAMUNGE_STATS_CHANGE_NORMAL_MEAN_VARIANCE;
  size_t minseg = options->min_segment_length;
  if (minseg == 0) minseg = options->cost == DATAMUNGE_STATS_CHANGE_NORMAL_MEAN ? 1 : 2;
  if (variance_cost && minseg < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pelt_changepoints: variance costs need segments of at least 2");

  const double d = options->cost == DATAMUNGE_STATS_CHANGE_NORMAL_MEAN_VARIANCE ? 2.0 : 1.0, logn = log((double)n);
  double beta = 0;
  switch (options->penalty) {
  case DATAMUNGE_STATS_PENALTY_MBIC: beta = (d + 2) * logn; break;
  case DATAMUNGE_STATS_PENALTY_BIC: beta = (d + 1) * logn; break;
  case DATAMUNGE_STATS_PENALTY_AIC: beta = 2 * (d + 1); break;
  case DATAMUNGE_STATS_PENALTY_HANNAN_QUINN: beta = 2 * (d + 1) * log(logn); break;
  case DATAMUNGE_STATS_PENALTY_NONE: beta = 0; break;
  case DATAMUNGE_STATS_PENALTY_MANUAL:
    if (!(options->penalty_value >= 0) || !isfinite(options->penalty_value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "pelt_changepoints: manual penalty must be finite and nonnegative");
    beta = options->penalty_value;
    break;
  }
  const int mbic = options->penalty == DATAMUNGE_STATS_PENALTY_MBIC;

  double mean = 0;
  for (size_t i = 0; i < n; ++i) mean += x[i];
  mean /= (double)n;
  const double mu = options->has_known_mean ? options->known_mean : mean;

  /* One block: s1, s2, s3, f, values (n + 1 doubles each); last, candidates, path (n + 1 each). */
  double* dbl = (double*)datamunge_alloc(5 * (n + 1) * sizeof(double));
  size_t* idx = (size_t*)datamunge_alloc(3 * (n + 1) * sizeof(size_t));
  if (!dbl || !idx) {
    datamunge_free(dbl);
    datamunge_free(idx);
    return no_memory();
  }
  double *s1 = dbl, *s2 = dbl + (n + 1), *s3 = dbl + 2 * (n + 1), *f = dbl + 3 * (n + 1), *values = dbl + 4 * (n + 1);
  size_t *last = idx, *candidates = idx + (n + 1), *path = idx + 2 * (n + 1);
  s1[0] = s2[0] = s3[0] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    s1[i + 1] = s1[i] + x[i];
    s2[i + 1] = s2[i] + x[i] * x[i];
    s3[i + 1] = s3[i] + (x[i] - mu) * (x[i] - mu);
  }
  const cp_sums sums = {s1, s2, s3};

  datamunge_stats_ChangepointResult r;
  memset(&r, 0, sizeof r);
  r.penalty = beta;
  for (size_t i = 0; i <= n; ++i) last[i] = 0;
  size_t ncp = 0;
  if (n >= 2 * minseg) {
    for (size_t i = 0; i <= n; ++i) f[i] = 0.0;
    f[0] = -beta;
    for (size_t j = minseg; j < 2 * minseg; ++j) f[j] = segment_cost(&sums, 0, j, options, mbic);
    size_t count = 2;
    candidates[0] = 0;
    candidates[1] = minseg;
    for (size_t t = 2 * minseg; t <= n; ++t) {
      size_t best = 0;
      for (size_t i = 0; i < count; ++i) {
        values[i] = f[candidates[i]] + segment_cost(&sums, candidates[i], t, options, mbic) + beta;
        if (values[i] < values[best]) best = i;
      }
      f[t] = values[best];
      last[t] = candidates[best];
      size_t kept = 0;
      for (size_t i = 0; i < count; ++i)
        if (values[i] <= f[t] + beta) candidates[kept++] = candidates[i];
      count = kept;
      candidates[count++] = t - (minseg - 1);
    }
    r.cost = f[n];
    for (size_t t = last[n]; t != 0; t = last[t]) path[ncp++] = t;
  } else {
    r.cost = segment_cost(&sums, 0, n, options, mbic);
  }
  r.changepoints = (size_t*)datamunge_alloc((ncp ? ncp : 1) * sizeof(size_t));
  r.means = (double*)datamunge_alloc((ncp + 1) * sizeof(double));
  r.variances = (double*)datamunge_alloc((ncp + 1) * sizeof(double));
  if (!r.changepoints || !r.means || !r.variances) {
    datamunge_stats_ChangepointResult_free(&r);
    datamunge_free(dbl);
    datamunge_free(idx);
    return no_memory();
  }
  r.changepoint_count = ncp;
  for (size_t i = 0; i < ncp; ++i) r.changepoints[i] = path[ncp - 1 - i];
  size_t start = 0;
  for (size_t j = 0; j <= ncp; ++j) {
    const size_t end = j < ncp ? r.changepoints[j] : n;
    const double m = (double)(end - start);
    const double s = s1[end] - s1[start];
    double ss = 0;
    for (size_t i = start; i < end; ++i) ss += (x[i] - s / m) * (x[i] - s / m);
    r.means[j] = s / m;
    r.variances[j] = ss / m;
    start = end;
  }
  datamunge_free(dbl);
  datamunge_free(idx);
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ CROPS penalty path */

/* One cached PELT run at a manual penalty. */
typedef struct cp_run {
  double beta;
  size_t m;
  double q;
  size_t* cps;
} cp_run;

typedef struct cp_runs {
  cp_run* items;
  size_t size, capacity;
} cp_runs;

static void runs_free(cp_runs* runs) {
  for (size_t i = 0; i < runs->size; ++i) datamunge_free(runs->items[i].cps);
  datamunge_free(runs->items);
}

/* The (cached) run at penalty beta. */
static datamunge_status run_at(cp_runs* runs, const double* x, size_t n, const datamunge_stats_PeltOptions* options,
                               double beta, cp_run* out) {
  for (size_t i = 0; i < runs->size; ++i)
    if (runs->items[i].beta == beta) {
      *out = runs->items[i];
      return DATAMUNGE_OK;
    }
  datamunge_stats_PeltOptions o = *options;
  o.penalty = DATAMUNGE_STATS_PENALTY_MANUAL;
  o.penalty_value = beta;
  datamunge_stats_ChangepointResult r;
  DATAMUNGE_TRY(datamunge_stats_pelt_changepoints(x, n, &o, &r));
  if (runs->size == runs->capacity) {
    const size_t cap = runs->capacity ? 2 * runs->capacity : 16;
    cp_run* grown = (cp_run*)datamunge_realloc(runs->items, cap * sizeof(cp_run));
    if (!grown) {
      datamunge_stats_ChangepointResult_free(&r);
      return no_memory();
    }
    runs->items = grown;
    runs->capacity = cap;
  }
  cp_run run;
  run.beta = beta;
  run.m = r.changepoint_count;
  run.q = r.cost - (double)run.m * beta;
  run.cps = r.changepoints;
  r.changepoints = NULL;
  datamunge_stats_ChangepointResult_free(&r);
  runs->items[runs->size++] = run;
  *out = run;
  return DATAMUNGE_OK;
}

/* Insertion sort of runs by ascending beta (keys are distinct). */
static void sort_runs(cp_run* a, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const cp_run v = a[i];
    size_t j = i;
    while (j > 0 && v.beta < a[j - 1].beta) {
      a[j] = a[j - 1];
      --j;
    }
    a[j] = v;
  }
}

void datamunge_stats_changepoint_path_free(datamunge_stats_ChangepointPathStep* steps, size_t count) {
  if (!steps) return;
  for (size_t i = 0; i < count; ++i) datamunge_free(steps[i].changepoints);
  datamunge_free(steps);
}

static datamunge_status penalty_path(const double* x, size_t n, const datamunge_stats_PeltOptions* options,
                                     double min_penalty, double max_penalty, cp_runs* runs, double* stack,
                                     datamunge_stats_ChangepointPathStep** steps, size_t* count) {
  size_t top = 0, cap = 64;
  stack[top++] = min_penalty;
  stack[top++] = max_penalty;
  double* st = stack;
  while (top > 0) {
    const double b1 = st[--top], b0 = st[--top];
    cp_run r0, r1, rc;
    DATAMUNGE_TRY(run_at(runs, x, n, options, b0, &r0));
    DATAMUNGE_TRY(run_at(runs, x, n, options, b1, &r1));
    if (r0.m <= r1.m + 1) continue;
    const double crossing = (r1.q - r0.q) / (double)(r0.m - r1.m);
    if (!(crossing > b0 && crossing < b1)) continue;
    DATAMUNGE_TRY(run_at(runs, x, n, options, crossing, &rc));
    if (rc.m != r1.m) {
      if (top + 4 > 2 * cap) {
        double* grown = (double*)datamunge_realloc(st == stack ? NULL : st, 4 * cap * sizeof(double));
        if (!grown) {
          if (st != stack) datamunge_free(st);
          return no_memory();
        }
        if (st == stack) memcpy(grown, stack, top * sizeof(double));
        st = grown;
        cap *= 2;
      }
      st[top++] = b0;
      st[top++] = crossing;
      st[top++] = crossing;
      st[top++] = b1;
    }
  }
  if (st != stack) datamunge_free(st);

  /* One segmentation per number of changes (the lowest cost), most changes first. */
  sort_runs(runs->items, runs->size);
  cp_run** best = (cp_run**)datamunge_alloc((runs->size ? runs->size : 1) * sizeof(cp_run*));
  if (!best) return no_memory();
  size_t nbest = 0;
  for (size_t i = 0; i < runs->size; ++i) {
    cp_run* r = &runs->items[i];
    size_t k = 0;
    while (k < nbest && best[k]->m != r->m) ++k;
    if (k == nbest)
      best[nbest++] = r;
    else if (r->q < best[k]->q)
      best[k] = r;
  }
  /* Order by descending number of changes (distinct). */
  for (size_t i = 1; i < nbest; ++i) {
    cp_run* v = best[i];
    size_t j = i;
    while (j > 0 && best[j - 1]->m < v->m) {
      best[j] = best[j - 1];
      --j;
    }
    best[j] = v;
  }
  datamunge_stats_ChangepointPathStep* out =
      (datamunge_stats_ChangepointPathStep*)datamunge_alloc((nbest ? nbest : 1) * sizeof *out);
  if (!out) {
    datamunge_free(best);
    return no_memory();
  }
  for (size_t i = 0; i < nbest; ++i) {
    out[i].penalty_low = min_penalty;
    out[i].penalty_high = max_penalty;
    out[i].changes = best[i]->m;
    out[i].cost = best[i]->q;
    out[i].changepoints = (size_t*)datamunge_alloc((best[i]->m ? best[i]->m : 1) * sizeof(size_t));
    if (!out[i].changepoints) {
      datamunge_stats_changepoint_path_free(out, i);
      datamunge_free(best);
      return no_memory();
    }
    if (best[i]->m) memcpy(out[i].changepoints, best[i]->cps, best[i]->m * sizeof(size_t));
  }
  datamunge_free(best);
  /* Intervals from the lower envelope of the lines Q_m + m beta. */
  for (size_t i = 0; i + 1 < nbest; ++i) {
    const double boundary = (out[i + 1].cost - out[i].cost) / (double)(out[i].changes - out[i + 1].changes);
    out[i].penalty_high = boundary < min_penalty ? min_penalty : (max_penalty < boundary ? max_penalty : boundary);
    out[i + 1].penalty_low = out[i].penalty_high;
  }
  size_t kept = 0;
  for (size_t i = 0; i < nbest; ++i) {
    if (out[i].penalty_high > out[i].penalty_low)
      out[kept++] = out[i];
    else
      datamunge_free(out[i].changepoints);
  }
  *steps = out;
  *count = kept;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_changepoint_penalty_path(const double* x, size_t n,
                                                          const datamunge_stats_PeltOptions* options,
                                                          double min_penalty, double max_penalty,
                                                          datamunge_stats_ChangepointPathStep** steps, size_t* count) {
  *steps = NULL;
  *count = 0;
  if (!(min_penalty >= 0) || !(max_penalty > min_penalty) || !isfinite(max_penalty))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "changepoint_penalty_path: need 0 <= min_penalty < max_penalty < infinity");
  cp_runs runs = {NULL, 0, 0};
  double stack[128];
  const datamunge_status s = penalty_path(x, n, options, min_penalty, max_penalty, &runs, stack, steps, count);
  runs_free(&runs);
  return s;
}
