/** @file evolutionary_programming.c
 *  @brief Classical Gaussian evolutionary programming under an evaluation budget
 *         (evolutionary_programming.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/evolutionary_programming.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double ep_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double ep_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Counts checked objective calls and keeps the earliest best point. */
typedef struct ep_counter {
  const datamunge_optim_ArbitraryFunction* function;   /**< Objective. */
  size_t                                   n;          /**< Dimension. */
  size_t                                   calls;      /**< Completed calls. */
  double*                                  best;       /**< Earliest best point (n). */
  double                                   best_value; /**< Best value (+inf before the first call). */
} ep_counter;

static datamunge_status ep_observe(ep_counter* c, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(c->function, x, c->n, value));
  ++c->calls;
  if (*value < c->best_value) {
    memcpy(c->best, x, c->n * sizeof(double));
    c->best_value = *value;
  }
  return DATAMUNGE_OK;
}

/** @brief Population slots: unit coordinates and scales (n each), loss and wins. */
typedef struct ep_pool {
  double* coordinates; /**< slots x n. */
  double* scales;      /**< slots x n. */
  double* loss;        /**< slots. */
  size_t* wins;        /**< slots. */
} ep_pool;

static void ep_copy(ep_pool* to, size_t i, const ep_pool* from, size_t k, size_t n) {
  memcpy(to->coordinates + i * n, from->coordinates + k * n, n * sizeof(double));
  memcpy(to->scales + i * n, from->scales + k * n, n * sizeof(double));
  to->loss[i] = from->loss[k];
  to->wins[i] = from->wins[k];
}

/** @brief Whether slot a ranks before slot b (more wins, then lower loss). */
static int ep_before(const ep_pool* p, size_t a, size_t b) {
  return p->wins[a] == p->wins[b] ? p->loss[a] < p->loss[b] : p->wins[a] > p->wins[b];
}

/** @brief Stable top-down merge sort of the slot order @p idx (count values) with scratch @p tmp. */
static void ep_sort(const ep_pool* p, size_t* idx, size_t* tmp, size_t count) {
  size_t mid, i, j, k;
  if (count < 2) return;
  mid = count / 2;
  ep_sort(p, idx, tmp, mid);
  ep_sort(p, idx + mid, tmp, count - mid);
  i = 0, j = mid, k = 0;
  while (i < mid && j < count) tmp[k++] = ep_before(p, idx[j], idx[i]) ? idx[j++] : idx[i++];
  while (i < mid) tmp[k++] = idx[i++];
  while (j < count) tmp[k++] = idx[j++];
  memcpy(idx, tmp, count * sizeof(size_t));
}

datamunge_optim_EvolutionaryProgrammingOptions datamunge_optim_EvolutionaryProgrammingOptions_default(void) {
  datamunge_optim_EvolutionaryProgrammingOptions o;
  o.evaluations   = 1000;
  o.seed          = 42;
  o.population    = 20;
  o.opponents     = 10;
  o.initial_scale = 0.2;
  return o;
}

/** @brief Maps a unit candidate into @p point and observes it. */
static datamunge_status ep_evaluate(ep_counter* c, const double* unit, const double* lower, const double* upper,
                                    double* point, double* value) {
  size_t j;
  for (j = 0; j < c->n; ++j) point[j] = ep_lerp(lower[j], upper[j], unit[j]);
  return ep_observe(c, point, value);
}

/** @brief A standard normal deviate as std::normal_distribution(0, 1) maps it (0 + 1 z). */
static datamunge_status ep_gaussian(datamunge_random_Source* rng, double* out) {
  double z = 0;
  DATAMUNGE_TRY(datamunge_random_normal(rng, &z));
  *out = 0.0 + 1.0 * z;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_EvolutionaryProgramming_optimize(
    const datamunge_optim_EvolutionaryProgrammingOptions* o, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  ep_counter                         c;
  ep_pool                            parents, combined;
  double *                           point = NULL, *best = NULL, *pool = NULL;
  size_t *                           counts = NULL, *idx, *tmp;
  size_t                             size, slots, i, j, total;
  double                             common_rate, local_rate;
  datamunge_status                   st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (o->population < 2 || o->opponents == 0 || !(o->initial_scale > 0 && o->initial_scale <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid evolutionary programming options");
  size  = o->evaluations < o->population ? o->evaluations : o->population;
  slots = 3 * size; /* parents (size) + combined (2 size) */
  if (n > SIZE_MAX / sizeof(double) / 4 || slots / 3 != size || (slots && 2 * n + 1 > SIZE_MAX / sizeof(double) / slots))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "evolutionary programming: out of memory");
  point  = (double*)datamunge_calloc(2 * n, sizeof(double));
  pool   = (double*)datamunge_calloc(slots * (2 * n + 1), sizeof(double));
  counts = (size_t*)datamunge_calloc(slots + 4 * size, sizeof(size_t));
  if (!point || !pool || !counts) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "evolutionary programming: out of memory");
    goto done;
  }
  best                 = point + n;
  parents.coordinates  = pool;
  parents.scales       = pool + size * n;
  parents.loss         = pool + 2 * size * n;
  combined.coordinates = pool + 2 * size * n + size;
  combined.scales      = combined.coordinates + 2 * size * n;
  combined.loss        = combined.scales + 2 * size * n;
  parents.wins         = counts;
  combined.wins        = counts + size;
  idx                  = counts + 3 * size;
  tmp                  = idx + 2 * size;

  memcpy(point, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(point, n, lower, upper, parents.coordinates);
  if (st != DATAMUNGE_OK) goto done;
  c.function   = function;
  c.n          = n;
  c.calls      = 0;
  c.best       = best;
  c.best_value = INFINITY;

  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (j = 0; j < n; ++j) parents.scales[j] = o->initial_scale;
  st = ep_observe(&c, point, &parents.loss[0]);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 1; i < size; ++i) {
    double* trial = parents.coordinates + i * n;
    for (j = 0; j < n; ++j) {
      double u = 0;
      st       = datamunge_random_uniform01(&rng, &u);
      if (st != DATAMUNGE_OK) goto done;
      trial[j] = 0.0 + u * (1.0 - 0.0);
    }
    for (j = 0; j < n; ++j) parents.scales[i * n + j] = o->initial_scale;
    st = ep_evaluate(&c, trial, lower, upper, point, &parents.loss[i]);
    if (st != DATAMUNGE_OK) goto done;
  }

  common_rate = 1.0 / sqrt(2.0 * (double)n);
  local_rate  = 1.0 / sqrt(2.0 * sqrt((double)n));
  while (c.calls < o->evaluations) {
    const size_t left  = o->evaluations - c.calls;
    const size_t count = left < size ? left : size;
    for (i = 0; i < size; ++i) ep_copy(&combined, i, &parents, i, n);
    for (i = 0; i < count; ++i) {
      const size_t slot = size + i;
      double       shared = 0;
      ep_copy(&combined, slot, &parents, i, n);
      st = ep_gaussian(&rng, &shared);
      if (st != DATAMUNGE_OK) goto done;
      shared = common_rate * shared;
      for (j = 0; j < n; ++j) {
        double* scale = combined.scales + slot * n + j;
        double* coord = combined.coordinates + slot * n + j;
        double  z     = 0;
        if (lower[j] == upper[j]) continue;
        st = ep_gaussian(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        *scale = ep_clamp(*scale * exp(shared + local_rate * z), 1e-12, 1.0);
        st     = ep_gaussian(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        *coord = ep_clamp(*coord + *scale * z, 0.0, 1.0);
      }
      st = ep_evaluate(&c, combined.coordinates + slot * n, lower, upper, point, &combined.loss[slot]);
      if (st != DATAMUNGE_OK) goto done;
    }
    if (c.calls == o->evaluations) break;

    total = size + count;
    for (i = 0; i < total; ++i) {
      combined.wins[i] = 0;
      for (j = 0; j < o->opponents; ++j) {
        uint64_t pick = 0;
        size_t   index;
        st = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(total - 2), &pick);
        if (st != DATAMUNGE_OK) goto done;
        index = (size_t)pick;
        if (index >= i) ++index;
        if (combined.loss[i] <= combined.loss[index]) ++combined.wins[i];
      }
    }
    for (i = 0; i < total; ++i) idx[i] = i;
    ep_sort(&combined, idx, tmp, total);
    for (i = 0; i < size; ++i) ep_copy(&parents, i, &combined, idx[i], n);
  }
  memcpy(coordinates, c.best, n * sizeof(double));
  *value = c.best_value;
done:
  datamunge_free(point);
  datamunge_free(pool);
  datamunge_free(counts);
  return st;
}
