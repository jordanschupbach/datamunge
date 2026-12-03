/** @file equi_energy_search.c
 *  @brief Bounded rolling energy rings and Metropolis archive jumps (equi_energy_search.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/equi_energy_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double ee_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double ee_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Counts checked objective calls and keeps the earliest best point. */
typedef struct ee_counter {
  const datamunge_optim_ArbitraryFunction* function;   /**< Objective. */
  size_t                                   n;          /**< Dimension. */
  size_t                                   calls;      /**< Completed calls. */
  double*                                  best;       /**< Earliest best point (n). */
  double                                   best_value; /**< Best value (+inf before the first call). */
} ee_counter;

static datamunge_status ee_observe(ee_counter* c, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(c->function, x, c->n, value));
  ++c->calls;
  if (*value < c->best_value) {
    memcpy(c->best, x, c->n * sizeof(double));
    c->best_value = *value;
  }
  return DATAMUNGE_OK;
}

/** @brief A FIFO of states (n positions and a value each), grown on demand. */
typedef struct ee_fifo {
  double* positions; /**< cap x n. */
  double* values;    /**< cap. */
  size_t  begin;     /**< First live slot. */
  size_t  end;       /**< One past the last live slot. */
  size_t  cap;       /**< Allocated slots. */
} ee_fifo;

static void ee_fifo_free(ee_fifo* f) {
  datamunge_free(f->positions);
  datamunge_free(f->values);
}

static datamunge_status ee_fifo_push(ee_fifo* f, size_t n, const double* position, double value) {
  if (f->end == f->cap && f->begin > 0) {
    const size_t live = f->end - f->begin;
    memmove(f->positions, f->positions + f->begin * n, live * n * sizeof(double));
    memmove(f->values, f->values + f->begin, live * sizeof(double));
    f->begin = 0;
    f->end   = live;
  }
  if (f->end == f->cap) {
    const size_t next = f->cap ? 2 * f->cap : 4;
    double *     p, *v;
    if (next < f->cap || next > SIZE_MAX / sizeof(double) / (n ? n : 1))
      return datamunge_error(DATAMUNGE_NO_MEMORY, "equi-energy search: out of memory");
    p = (double*)datamunge_realloc(f->positions, next * (n ? n : 1) * sizeof(double));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "equi-energy search: out of memory");
    f->positions = p;
    v            = (double*)datamunge_realloc(f->values, next * sizeof(double));
    if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "equi-energy search: out of memory");
    f->values = v;
    f->cap    = next;
  }
  memcpy(f->positions + f->end * n, position, n * sizeof(double));
  f->values[f->end++] = value;
  return DATAMUNGE_OK;
}

/** @brief The origin-aligned energy ring of a loss. */
static long double ee_ring(double loss, double width) { return floorl((long double)loss / width); }

static const double ee_default_temperatures[3] = {0.2, 1, 5};

datamunge_optim_EquiEnergyOptions datamunge_optim_EquiEnergyOptions_default(void) {
  datamunge_optim_EquiEnergyOptions o;
  o.evaluations       = 1000;
  o.seed              = 42;
  o.temperatures      = ee_default_temperatures;
  o.temperature_count = 3;
  o.ring_width        = 1;
  o.jump_probability  = 0.25;
  o.proposal_scale    = 0.15;
  o.history_capacity  = 128;
  return o;
}

/** @brief Maps a unit point into @p point and observes it. */
static datamunge_status ee_evaluate(ee_counter* c, const double* unit, const double* lower, const double* upper,
                                    double* point, double* value) {
  size_t j;
  for (j = 0; j < c->n; ++j) point[j] = ee_lerp(lower[j], upper[j], unit[j]);
  return ee_observe(c, point, value);
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status ee_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_EquiEnergySearch_run(const datamunge_optim_EquiEnergyOptions* o,
                                                      const datamunge_optim_ArbitraryFunction* function,
                                                      const double* start, size_t n, const double* lower,
                                                      size_t lower_size, const double* upper, size_t upper_size,
                                                      double* coordinates, datamunge_optim_EquiEnergyResult* result) {
  const double* ladder = o->temperatures;
  const size_t  rungs  = o->temperature_count;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  ee_counter                         c;
  ee_fifo*                           archive = NULL;
  double *point = NULL, *best = NULL, *chains = NULL, *values = NULL, *trial = NULL;
  double  previous = 0;
  size_t  count, i, j, jumps = 0, accepted = 0;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (rungs < 2 || o->history_capacity == 0 ||
      !(o->ring_width > 0 && isfinite(o->ring_width) && o->jump_probability >= 0 && o->jump_probability <= 1 &&
        o->proposal_scale > 0 && o->proposal_scale <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid equi-energy options");
  for (i = 0; i < rungs; ++i) {
    if (!(isfinite(ladder[i]) && ladder[i] > previous))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "Equi-energy temperatures must be positive and strictly increasing");
    previous = ladder[i];
  }
  count = o->evaluations < rungs ? o->evaluations : rungs;
  if (n > SIZE_MAX / sizeof(double) / (count + 3))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "equi-energy search: out of memory");
  point   = (double*)datamunge_calloc(3 * n, sizeof(double));
  chains  = (double*)datamunge_calloc(count * n, sizeof(double));
  values  = (double*)datamunge_calloc(count, sizeof(double));
  archive = (ee_fifo*)datamunge_calloc(count, sizeof(ee_fifo));
  if (!point || !chains || !values || !archive) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "equi-energy search: out of memory");
    goto done;
  }
  best  = point + n;
  trial = point + 2 * n;
  memcpy(point, start, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(point, n, lower, upper, chains);
  if (st != DATAMUNGE_OK) goto done;
  c.function   = function;
  c.n          = n;
  c.calls      = 0;
  c.best       = best;
  c.best_value = INFINITY;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  st = ee_observe(&c, point, &values[0]);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 1; i < count; ++i) {
    double* position = chains + i * n;
    for (j = 0; j < n; ++j)
      if (lower[j] != upper[j]) {
        st = ee_uniform(&rng, &position[j]);
        if (st != DATAMUNGE_OK) goto done;
      }
    st = ee_evaluate(&c, position, lower, upper, point, &values[i]);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (i = 0; i < count; ++i) {
    st = ee_fifo_push(&archive[i], n, chains + i * n, values[i]);
    if (st != DATAMUNGE_OK) goto done;
  }
  while (c.calls < o->evaluations) {
    for (i = count; i > 0 && c.calls < o->evaluations;) {
      double* chain = chains + (--i) * n;
      double  candidate = 0, u = 0;
      int     accept;
      memcpy(trial, chain, n * sizeof(double));
      for (j = 0; j < n; ++j) {
        if (lower[j] != upper[j]) {
          double z = 0;
          st       = datamunge_random_normal(&rng, &z);
          if (st != DATAMUNGE_OK) goto done;
          trial[j] = ee_clamp(trial[j] + o->proposal_scale * (0.0 + 1.0 * z), 0.0, 1.0);
        }
      }
      st = ee_evaluate(&c, trial, lower, upper, point, &candidate);
      if (st != DATAMUNGE_OK) goto done;
      accept = candidate <= values[i];
      if (!accept) {
        st = ee_uniform(&rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        accept = u < expl(((long double)values[i] - candidate) / ladder[i]);
      }
      if (accept) {
        memcpy(chain, trial, n * sizeof(double));
        values[i] = candidate;
      }
      if (i + 1 < count) {
        st = ee_uniform(&rng, &u);
        if (st != DATAMUNGE_OK) goto done;
      }
      if (i + 1 < count && u < o->jump_probability) {
        const ee_fifo*    warm     = &archive[i + 1];
        const long double band     = ee_ring(values[i], o->ring_width);
        size_t            eligible = 0, s;
        for (s = warm->begin; s < warm->end; ++s) eligible += ee_ring(warm->values[s], o->ring_width) == band;
        if (eligible) {
          uint64_t          pick = 0;
          long double       beta_difference;
          size_t            guide = warm->begin;
          ++jumps;
          st = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(eligible - 1), &pick);
          if (st != DATAMUNGE_OK) goto done;
          for (s = warm->begin; s < warm->end; ++s) {
            if (ee_ring(warm->values[s], o->ring_width) != band) continue;
            if (pick-- == 0) {
              guide = s;
              break;
            }
          }
          beta_difference = (1 - (long double)ladder[i] / ladder[i + 1]) / ladder[i];
          accept          = warm->values[guide] <= values[i];
          if (!accept) {
            st = ee_uniform(&rng, &u);
            if (st != DATAMUNGE_OK) goto done;
            accept = u < expl(beta_difference * ((long double)values[i] - warm->values[guide]));
          }
          if (accept) {
            memcpy(chain, warm->positions + guide * n, n * sizeof(double));
            values[i] = warm->values[guide];
            ++accepted;
          }
        }
      }
      if (archive[i].end - archive[i].begin == o->history_capacity) ++archive[i].begin;
      st = ee_fifo_push(&archive[i], n, chain, values[i]);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  memcpy(coordinates, best, n * sizeof(double));
  result->value          = c.best_value;
  result->evaluations    = c.calls;
  result->jumps          = jumps;
  result->accepted_jumps = accepted;
done:
  if (archive)
    for (i = 0; i < count; ++i) ee_fifo_free(&archive[i]);
  datamunge_free(archive);
  datamunge_free(point);
  datamunge_free(chains);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_optim_EquiEnergySearch_optimize(const datamunge_optim_EquiEnergyOptions* options,
                                                           const datamunge_optim_ArbitraryFunction* function,
                                                           double* coordinates, size_t n, const double* lower,
                                                           size_t lower_size, const double* upper,
                                                           size_t upper_size, double* value) {
  datamunge_optim_EquiEnergyResult r;
  DATAMUNGE_TRY(datamunge_optim_EquiEnergySearch_run(options, function, coordinates, n, lower, lower_size, upper,
                                                     upper_size, coordinates, &r));
  *value = r.value;
  return DATAMUNGE_OK;
}
