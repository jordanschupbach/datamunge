/** @file stochastic_local_search.c
 *  @brief Stochastic local search and hybrid restarts of Solis-Wets descents in a box.
 */
#include <datamunge/optim/stochastic_local_search.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/random_search.h>
#include <datamunge/random/random.h>

#include "boxed_search_detail.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double sls_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi). */
static double sls_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status sls_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

/** @brief Standard normal as std::normal_distribution(0, 1) maps it. */
static datamunge_status sls_normal(datamunge_random_Source* rng, double* out) {
  double z = 0;
  DATAMUNGE_TRY(datamunge_random_normal(rng, &z));
  *out = z * 1.0 + 0.0;
  return DATAMUNGE_OK;
}

static datamunge_status sls_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

datamunge_optim_StochasticLocalOptions datamunge_optim_StochasticLocalOptions_default(void) {
  datamunge_optim_StochasticLocalOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.method = DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING;
  o.initial_scale = 0.2;
  o.update_interval = 10;
  o.scale_factor = 0.85;
  return o;
}

datamunge_optim_HybridSearchOptions datamunge_optim_HybridSearchOptions_default(void) {
  datamunge_optim_HybridSearchOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.method = DATAMUNGE_OPTIM_HYBRID_MULTISTART;
  o.local_evaluations = 64;
  o.local_step = 0.15;
  o.hop_scale = 0.2;
  o.temperature = 1;
  o.sample_batch = 16;
  o.sample_fraction = 0.25;
  o.linkage_scale = 1;
  return o;
}

datamunge_status datamunge_optim_StochasticLocalSearch_optimize(const datamunge_optim_StochasticLocalOptions* o,
                                                                const datamunge_optim_ArbitraryFunction* function,
                                                                double* coordinates, size_t n, const double* lower,
                                                                size_t lower_size, const double* upper,
                                                                size_t upper_size, double* value) {
  const datamunge_optim_StochasticLocalMethod method = o->method;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  double *block, *best, *unit, *point, *trial, *swap, best_value = 0, scale = o->initial_scale;
  size_t successes = 0, call, axis;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (!(o->initial_scale > 0 && o->initial_scale <= 1) ||
      (method != DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING && method != DATAMUNGE_OPTIM_LOCAL_LUUS_JAAKOLA &&
       method != DATAMUNGE_OPTIM_LOCAL_ONE_PLUS_ONE) ||
      (method != DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING &&
       !(o->update_interval > 0 && o->scale_factor > 0 && o->scale_factor < 1)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid stochastic local search controls");
  if (n > SIZE_MAX / sizeof(double) / 4) return sls_oom();
  block = (double*)datamunge_calloc(4 * n, sizeof(double));
  if (!block) return sls_oom();
  best = block;
  unit = block + n;
  point = block + 2 * n;
  trial = block + 3 * n;
  memcpy(best, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(best, n, lower, upper, unit);
  if (st != DATAMUNGE_OK) goto done;
  st = datamunge_optim_detail_score(function, best, n, &best_value);
  if (st != DATAMUNGE_OK) goto done;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (call = 1; call < o->evaluations; ++call) {
    double v = 0;
    for (axis = 0; axis < n; ++axis) {
      if (method == DATAMUNGE_OPTIM_LOCAL_LUUS_JAAKOLA) {
        const double a = unit[axis] - scale, b = unit[axis] + scale;
        const double lo = 0.0 < a ? a : 0.0;
        const double hi = b < 1.0 ? b : 1.0;
        double u = 0;
        st = sls_uniform(&rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        trial[axis] = sls_lerp(lo, hi, u);
      } else {
        double z = 0;
        st = sls_normal(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        trial[axis] = sls_clamp(unit[axis] + scale * z, 0.0, 1.0);
      }
      point[axis] = sls_lerp(lower[axis], upper[axis], trial[axis]);
    }
    st = datamunge_optim_detail_score(function, point, n, &v);
    if (st != DATAMUNGE_OK) goto done;
    if (v < best_value) {
      best_value = v;
      memcpy(best, point, n * sizeof(double));
      swap = unit;
      unit = trial;
      trial = swap;
      ++successes;
    }
    if (method != DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING && call % o->update_interval == 0) {
      if (method == DATAMUNGE_OPTIM_LOCAL_LUUS_JAAKOLA ||
          (long double)successes * 5 < (long double)o->update_interval) {
        scale *= o->scale_factor;
      } else if ((long double)successes * 5 > (long double)o->update_interval) {
        const double t = scale / o->scale_factor;
        scale = t < 1.0 ? t : 1.0;
      }
      successes = 0;
    }
  }
  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(block);
  return st;
}

/* ------------------------------------------------------------------ hybrid search */

/** @brief Objective wrapper counting calls and keeping the earliest best point (C++ CountingObjective). */
typedef struct sls_Counter {
  const datamunge_optim_ArbitraryFunction* inner;
  size_t calls;
  double* best;
  double best_value;
} sls_Counter;

static datamunge_status sls_counter_evaluate(void* self, const double* x, size_t n, double* value) {
  sls_Counter* c = (sls_Counter*)self;
  double v = 0;
  DATAMUNGE_TRY(datamunge_optim_detail_score(c->inner, x, n, &v));
  ++c->calls;
  if (v < c->best_value) {
    memcpy(c->best, x, n * sizeof(double));
    c->best_value = v;
  }
  *value = v;
  return DATAMUNGE_OK;
}

/** @brief Shared state of one hybrid run. */
typedef struct sls_Hybrid {
  const datamunge_optim_HybridSearchOptions* o;
  sls_Counter counter;
  datamunge_optim_ArbitraryFunction observe;
  datamunge_random_Source rng;
  const double* lower;
  const double* upper;
  size_t n;
} sls_Hybrid;

/** @brief One Solis-Wets descent from @p point (in place) with the remaining budget. */
static datamunge_status sls_local(sls_Hybrid* h, double* point, double* value) {
  const size_t remaining = h->o->evaluations - h->counter.calls;
  datamunge_optim_SolisWetsOptions so;
  uint64_t seed = 0;
  DATAMUNGE_TRY(datamunge_random_next_u64(&h->rng, &seed));
  so.evaluations = remaining < h->o->local_evaluations ? remaining : h->o->local_evaluations;
  so.seed = seed;
  so.initial_step = h->o->local_step;
  return datamunge_optim_SolisWets_optimize(&so, &h->observe, point, h->n, h->lower, h->n, h->upper, h->n, value);
}

/** @brief A uniform point in the box (one fresh uniform distribution per call). */
static datamunge_status sls_uniform_point(sls_Hybrid* h, double* point) {
  size_t j;
  for (j = 0; j < h->n; ++j) {
    double u = 0;
    DATAMUNGE_TRY(sls_uniform(&h->rng, &u));
    point[j] = sls_lerp(h->lower[j], h->upper[j], u);
  }
  return DATAMUNGE_OK;
}

static int sls_linked(const double* a, const double* b, size_t n, double radius_squared) {
  double squared_distance = 0;
  size_t axis;
  for (axis = 0; axis < n; ++axis) {
    const double delta = a[axis] - b[axis];
    squared_distance += delta * delta;
    if (squared_distance > radius_squared) return 0;
  }
  return 1;
}

/** @brief MLSL sample: point and normalized point share one allocation of 2n doubles. */
typedef struct sls_Sample {
  double* point;
  double* unit;
  double value;
  int launched;
} sls_Sample;

/** @brief Stable merge sort of samples by ascending value. */
static void sls_sort(sls_Sample* a, sls_Sample* tmp, size_t count) {
  size_t width, lo;
  for (width = 1; width < count; width *= 2) {
    for (lo = 0; lo < count; lo += 2 * width) {
      size_t mid = lo + width, hi = lo + 2 * width, i = lo, j, k = lo;
      if (mid > count) mid = count;
      if (hi > count || hi < lo) hi = count;
      j = mid;
      while (i < mid && j < hi) tmp[k++] = a[j].value < a[i].value ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, count * sizeof *a);
    if (width > count / 2) break;
  }
}

/** @brief Appends @p s, doubling the capacity (the sort buffer grows alongside). */
static datamunge_status sls_push(sls_Sample** samples, sls_Sample** tmp, size_t* count, size_t* cap, sls_Sample s) {
  if (*count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    sls_Sample* a;
    if (next > SIZE_MAX / sizeof(sls_Sample)) return sls_oom();
    a = (sls_Sample*)datamunge_realloc(*samples, next * sizeof(sls_Sample));
    if (!a) return sls_oom();
    *samples = a;
    a = (sls_Sample*)datamunge_realloc(*tmp, next * sizeof(sls_Sample));
    if (!a) return sls_oom();
    *tmp = a;
    *cap = next;
  }
  (*samples)[(*count)++] = s;
  return DATAMUNGE_OK;
}

/** @brief Multi-level single linkage from the clamped start @p initial. */
static datamunge_status sls_mlsl(sls_Hybrid* h, const double* initial) {
  const datamunge_optim_HybridSearchOptions* o = h->o;
  const size_t n = h->n;
  size_t dimension = 0, j, count = 0, cap = 0, n_minima = 0, cap_minima = 0, i, m;
  sls_Sample *samples = NULL, *tmp = NULL, s;
  double **minima = NULL, *point = NULL;
  datamunge_status st = DATAMUNGE_OK;

  for (j = 0; j < n; ++j) dimension += h->lower[j] != h->upper[j];
  dimension = 1 < dimension ? dimension : 1;
  point = (double*)datamunge_calloc(n, sizeof(double));
  s.point = (double*)datamunge_calloc(2 * n, sizeof(double));
  if (!point || !s.point) {
    datamunge_free(s.point);
    st = sls_oom();
    goto done;
  }
  s.unit = s.point + n;
  s.launched = 0;
  memcpy(s.point, initial, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(s.point, n, h->lower, h->upper, s.unit);
  if (st == DATAMUNGE_OK) st = sls_counter_evaluate(&h->counter, s.point, n, &s.value);
  if (st == DATAMUNGE_OK) st = sls_push(&samples, &tmp, &count, &cap, s);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.point);
    goto done;
  }
  while (h->counter.calls < o->evaluations) {
    const size_t left = o->evaluations - h->counter.calls;
    const size_t batch = left < o->sample_batch ? left : o->sample_batch;
    double nd, radius;
    size_t eligible, ceiling;
    for (i = 0; i < batch; ++i) {
      s.point = (double*)datamunge_calloc(2 * n, sizeof(double));
      if (!s.point) {
        st = sls_oom();
        goto done;
      }
      s.unit = s.point + n;
      s.launched = 0;
      st = sls_uniform_point(h, s.point);
      if (st == DATAMUNGE_OK) st = datamunge_optim_detail_normalize_start(s.point, n, h->lower, h->upper, s.unit);
      if (st == DATAMUNGE_OK) st = sls_counter_evaluate(&h->counter, s.point, n, &s.value);
      if (st == DATAMUNGE_OK) st = sls_push(&samples, &tmp, &count, &cap, s);
      if (st != DATAMUNGE_OK) {
        datamunge_free(s.point);
        goto done;
      }
    }
    nd = (double)count;
    radius = o->linkage_scale * pow(log(nd) / nd, 1.0 / (double)dimension);
    ceiling = (size_t)ceil(o->sample_fraction * nd);
    eligible = ceiling < count ? ceiling : count;
    sls_sort(samples, tmp, count);
    for (i = 0; i < eligible && h->counter.calls < o->evaluations; ++i) {
      sls_Sample* sample = &samples[i];
      const double r2 = radius * radius;
      double* unit;
      double v = 0;
      int near = 0;
      if (sample->launched) continue;
      for (m = 0; !near && m < n_minima; ++m) near = sls_linked(sample->unit, minima[m], n, r2);
      for (m = 0; !near && m < i; ++m) near = sls_linked(sample->unit, samples[m].unit, n, r2);
      if (near) continue;
      memcpy(point, sample->point, n * sizeof(double));
      st = sls_local(h, point, &v);
      if (st != DATAMUNGE_OK) goto done;
      sample->launched = 1;
      if (n_minima == cap_minima) {
        const size_t next = cap_minima ? 2 * cap_minima : 16;
        double** grown = next > SIZE_MAX / sizeof(double*) ? NULL
                                                           : (double**)datamunge_realloc(minima, next * sizeof(double*));
        if (!grown) {
          st = sls_oom();
          goto done;
        }
        minima = grown;
        cap_minima = next;
      }
      unit = (double*)datamunge_calloc(n, sizeof(double));
      if (!unit) {
        st = sls_oom();
        goto done;
      }
      minima[n_minima++] = unit;
      st = datamunge_optim_detail_normalize_start(point, n, h->lower, h->upper, unit);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
done:
  for (i = 0; i < count; ++i) datamunge_free(samples[i].point);
  for (i = 0; i < n_minima; ++i) datamunge_free(minima[i]);
  datamunge_free(samples);
  datamunge_free(tmp);
  datamunge_free(minima);
  datamunge_free(point);
  return st;
}

datamunge_status datamunge_optim_HybridRandomSearch_optimize(const datamunge_optim_HybridSearchOptions* o,
                                                             const datamunge_optim_ArbitraryFunction* function,
                                                             double* coordinates, size_t n, const double* lower,
                                                             size_t lower_size, const double* upper,
                                                             size_t upper_size, double* value) {
  const datamunge_optim_HybridSearchMethod method = o->method;
  datamunge_random_MersenneTwister64 engine;
  sls_Hybrid h;
  double *block, *current, *center, *candidate, current_value = 0;
  size_t j;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (o->local_evaluations == 0 || !(o->local_step > 0 && o->local_step <= 1) ||
      (method != DATAMUNGE_OPTIM_HYBRID_MULTISTART && method != DATAMUNGE_OPTIM_HYBRID_BASIN_HOPPING &&
       method != DATAMUNGE_OPTIM_HYBRID_MLSL) ||
      (method == DATAMUNGE_OPTIM_HYBRID_BASIN_HOPPING &&
       !(isfinite(o->temperature) && o->temperature > 0 && o->hop_scale > 0 && o->hop_scale <= 1)) ||
      (method == DATAMUNGE_OPTIM_HYBRID_MLSL &&
       !(o->sample_batch > 0 && o->sample_fraction > 0 && o->sample_fraction <= 1 && isfinite(o->linkage_scale) &&
         o->linkage_scale > 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid hybrid random search controls");
  if (n > SIZE_MAX / sizeof(double) / 4) return sls_oom();
  block = (double*)datamunge_calloc(4 * n, sizeof(double));
  if (!block) return sls_oom();
  current = block;
  center = block + n;
  candidate = block + 2 * n;
  memcpy(current, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(current, n, lower, upper, center);
  if (st != DATAMUNGE_OK) goto done;
  h.o = o;
  h.counter.inner = function;
  h.counter.calls = 0;
  h.counter.best = block + 3 * n;
  h.counter.best_value = INFINITY;
  h.observe.self = &h.counter;
  h.observe.evaluate = sls_counter_evaluate;
  h.lower = lower;
  h.upper = upper;
  h.n = n;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  h.rng = datamunge_random_MersenneTwister64_source(&engine);

  if (method == DATAMUNGE_OPTIM_HYBRID_MLSL) {
    st = sls_mlsl(&h, current);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    st = sls_local(&h, current, &current_value);
    if (st != DATAMUNGE_OK) goto done;
    memset(center, 0, n * sizeof(double));
    st = datamunge_optim_detail_normalize_start(current, n, lower, upper, center);
    if (st != DATAMUNGE_OK) goto done;
    while (h.counter.calls < o->evaluations) {
      if (method == DATAMUNGE_OPTIM_HYBRID_MULTISTART) {
        double v = 0;
        st = sls_uniform_point(&h, candidate);
        if (st == DATAMUNGE_OK) st = sls_local(&h, candidate, &v);
        if (st != DATAMUNGE_OK) goto done;
      } else {
        double v = 0, u = 0;
        int accept;
        for (j = 0; j < n; ++j) {
          double z = 0;
          st = sls_normal(&h.rng, &z);
          if (st != DATAMUNGE_OK) goto done;
          candidate[j] = sls_lerp(lower[j], upper[j], sls_clamp(center[j] + o->hop_scale * z, 0.0, 1.0));
        }
        st = sls_local(&h, candidate, &v);
        if (st != DATAMUNGE_OK) goto done;
        accept = v <= current_value;
        if (!accept) {
          st = sls_uniform(&h.rng, &u);
          if (st != DATAMUNGE_OK) goto done;
          accept = u < exp((current_value - v) / o->temperature);
        }
        if (accept) {
          memset(center, 0, n * sizeof(double));
          st = datamunge_optim_detail_normalize_start(candidate, n, lower, upper, center);
          if (st != DATAMUNGE_OK) goto done;
          current_value = v;
        }
      }
    }
  }
  memcpy(coordinates, h.counter.best, n * sizeof(double));
  *value = h.counter.best_value;
done:
  datamunge_free(block);
  return st;
}
