/** @file particle_swarm_variants.c
 *  @brief Particle swarm update rules under an explicit evaluation budget
 *         (particle_swarm_variants.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/particle_swarm_variants.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double ps_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::midpoint for double, per the P0811R3 reference algorithm. */
static double ps_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2, abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double ps_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief std::clamp for long double. */
static long double ps_clampl(long double v, long double lo, long double hi) {
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status ps_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

/** @brief A uniform index in [0, top]. */
static datamunge_status ps_index(datamunge_random_Source* rng, size_t top, size_t* out) {
  uint64_t v = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)top, &v));
  *out = (size_t)v;
  return DATAMUNGE_OK;
}

/** @brief Continuous swarm state (size particles of n coordinates). */
typedef struct ps_swarm {
  const datamunge_optim_ArbitraryFunction* function;
  const double *                           lower, *upper;
  size_t                                   n, size, calls;
  double *                                 point, *best, *velocity, *value; /**< size x n, size x n, size x n, size. */
  size_t *                                 exemplars, *stalled;             /**< size x n, size. */
  double *                                 global, *global_best, *mapped;   /**< n each. */
  double                                   global_value;
} ps_swarm;

/** @brief Maps a unit point, scores it once and updates the global record. */
static datamunge_status ps_observe(ps_swarm* s, const double* unit, double* value) {
  size_t j;
  for (j = 0; j < s->n; ++j) s->mapped[j] = ps_lerp(s->lower[j], s->upper[j], unit[j]);
  DATAMUNGE_TRY(datamunge_optim_detail_score(s->function, s->mapped, s->n, value));
  ++s->calls;
  if (*value < s->global_value) {
    s->global_value = *value;
    memcpy(s->global, unit, s->n * sizeof(double));
    memcpy(s->global_best, s->mapped, s->n * sizeof(double));
  }
  return DATAMUNGE_OK;
}

/** @brief Lower-loss particle of two distinct peers sampled without @p self. */
static datamunge_status ps_exemplar(const ps_swarm* s, size_t self, datamunge_random_Source* rng, size_t* out) {
  size_t a = 0, b = 0, lo, hi;
  DATAMUNGE_TRY(ps_index(rng, s->size - 2, &a));
  if (a >= self) ++a;
  DATAMUNGE_TRY(ps_index(rng, s->size - 3, &b));
  lo = a < self ? a : self;
  hi = self < a ? a : self;
  if (b >= lo) ++b;
  if (b >= hi) ++b;
  *out = s->value[a] <= s->value[b] ? a : b;
  return DATAMUNGE_OK;
}

/** @brief Refreshes the per-axis learning guides of particle @p self. */
static datamunge_status ps_refresh(ps_swarm* s, size_t self, datamunge_random_Source* rng) {
  const double fraction    = (double)self / (double)(s->size - 1);
  const double probability = 0.05 + 0.45 * expm1(10 * fraction) / expm1(10.0);
  size_t*      guides      = s->exemplars + self * s->n;
  int          external    = 0;
  size_t       j;
  for (j = 0; j < s->n; ++j) {
    int learn = 0;
    guides[j] = self;
    DATAMUNGE_TRY(datamunge_random_bernoulli(rng, probability, &learn));
    if (learn) {
      DATAMUNGE_TRY(ps_exemplar(s, self, rng, &guides[j]));
      external = 1;
    }
  }
  if (!external) {
    size_t k = 0;
    DATAMUNGE_TRY(ps_index(rng, s->n - 1, &k));
    DATAMUNGE_TRY(ps_exemplar(s, self, rng, &guides[k]));
  }
  s->stalled[self] = 0;
  return DATAMUNGE_OK;
}

/** @brief Scores the proposed positions of the first @p count particles and updates their records. */
static datamunge_status ps_update_personal(ps_swarm* s, size_t count) {
  size_t i;
  for (i = 0; i < count; ++i) {
    double v = 0;
    DATAMUNGE_TRY(ps_observe(s, s->point + i * s->n, &v));
    if (v < s->value[i]) {
      s->value[i] = v;
      memcpy(s->best + i * s->n, s->point + i * s->n, s->n * sizeof(double));
      s->stalled[i] = 0;
    } else {
      ++s->stalled[i];
    }
  }
  return DATAMUNGE_OK;
}

datamunge_optim_ParticleSwarmSearchOptions datamunge_optim_ParticleSwarmSearchOptions_default(void) {
  datamunge_optim_ParticleSwarmSearchOptions o;
  o.evaluations    = 1000;
  o.seed           = 42;
  o.rule           = DATAMUNGE_OPTIM_SWARM_BARE_BONES;
  o.population     = 20;
  o.inertia        = 0.7298;
  o.attraction     = 1.49618;
  o.velocity_limit = 0.5;
  o.ring_radius    = 2;
  o.refresh_after  = 7;
  return o;
}

datamunge_optim_BinarySwarmOptions datamunge_optim_BinarySwarmOptions_default(void) {
  datamunge_optim_BinarySwarmOptions o;
  o.evaluations    = 1000;
  o.seed           = 42;
  o.population     = 20;
  o.inertia        = 0.7298;
  o.cognitive      = 1.49618;
  o.social         = 1.49618;
  o.velocity_limit = 6;
  return o;
}

datamunge_status datamunge_optim_ParticleSwarmSearch_optimize(const datamunge_optim_ParticleSwarmSearchOptions* o,
                                                              const datamunge_optim_ArbitraryFunction* function,
                                                              double* coordinates, size_t n, const double* lower,
                                                              size_t lower_size, const double* upper,
                                                              size_t upper_size, double* value) {
  const datamunge_optim_ParticleSwarmRule rule = o->rule;
  datamunge_random_MersenneTwister64      engine;
  datamunge_random_Source                 rng;
  ps_swarm                                s;
  double*                                 block = NULL;
  size_t*                                 counts = NULL;
  size_t                                  size, i, j, k, radius, neighborhood, half;
  datamunge_status                        st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (o->population < 3 ||
      (rule != DATAMUNGE_OPTIM_SWARM_BARE_BONES && rule != DATAMUNGE_OPTIM_SWARM_FULLY_INFORMED &&
       rule != DATAMUNGE_OPTIM_SWARM_COMPREHENSIVE_LEARNING) ||
      (rule != DATAMUNGE_OPTIM_SWARM_BARE_BONES &&
       !(o->inertia >= 0 && o->inertia <= 1 && isfinite(o->attraction) && o->attraction > 0 &&
         o->velocity_limit > 0 && o->velocity_limit <= 1)) ||
      (rule == DATAMUNGE_OPTIM_SWARM_FULLY_INFORMED && o->ring_radius == 0) ||
      (rule == DATAMUNGE_OPTIM_SWARM_COMPREHENSIVE_LEARNING && o->refresh_after == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid continuous swarm controls");
  size = o->evaluations < o->population ? o->evaluations : o->population;
  if (size > SIZE_MAX / sizeof(double) / 4 / n - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "particle swarm: out of memory");
  block  = (double*)datamunge_calloc(3 * size * n + size + 3 * n, sizeof(double));
  counts = (size_t*)datamunge_calloc(size * n + size, sizeof(size_t));
  if (!block || !counts) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "particle swarm: out of memory");
    goto done;
  }
  s.function     = function;
  s.lower        = lower;
  s.upper        = upper;
  s.n            = n;
  s.size         = size;
  s.point        = block;
  s.best         = block + size * n;
  s.velocity     = block + 2 * size * n;
  s.value        = block + 3 * size * n;
  s.global       = s.value + size;
  s.global_best  = s.global + n;
  s.mapped       = s.global_best + n;
  s.exemplars    = counts;
  s.stalled      = counts + size * n;

  memcpy(s.global_best, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(s.global_best, n, lower, upper, s.global);
  if (st != DATAMUNGE_OK) goto done;
  st = datamunge_optim_detail_score(function, s.global_best, n, &s.global_value);
  if (st != DATAMUNGE_OK) goto done;
  s.calls = 1;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  memcpy(s.point, s.global, n * sizeof(double));
  memcpy(s.best, s.global, n * sizeof(double));
  s.value[0] = s.global_value;
  for (i = 1; i < size; ++i) {
    double* p = s.point + i * n;
    for (j = 0; j < n; ++j)
      if (lower[j] != upper[j]) {
        st = ps_uniform(&rng, &p[j]);
        if (st != DATAMUNGE_OK) goto done;
      }
    st = ps_observe(&s, p, &s.value[i]);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(s.best + i * n, p, n * sizeof(double));
  }
  if (rule == DATAMUNGE_OPTIM_SWARM_COMPREHENSIVE_LEARNING && s.calls < o->evaluations)
    for (i = 0; i < size; ++i) {
      st = ps_refresh(&s, i, &rng);
      if (st != DATAMUNGE_OK) goto done;
    }

  half         = size / 2;
  radius       = half < o->ring_radius ? half : o->ring_radius;
  neighborhood = 2 * radius + 1 < size ? 2 * radius + 1 : size;
  while (s.calls < o->evaluations) {
    const size_t left  = o->evaluations - s.calls;
    const size_t count = left < size ? left : size;
    for (i = 0; i < count; ++i) {
      double* point    = s.point + i * n;
      double* best     = s.best + i * n;
      double* velocity = s.velocity + i * n;
      if (rule == DATAMUNGE_OPTIM_SWARM_COMPREHENSIVE_LEARNING && s.stalled[i] >= o->refresh_after) {
        st = ps_refresh(&s, i, &rng);
        if (st != DATAMUNGE_OK) goto done;
      }
      for (j = 0; j < n; ++j) {
        double direction = 0;
        if (lower[j] == upper[j]) continue;
        if (rule == DATAMUNGE_OPTIM_SWARM_BARE_BONES) {
          const double width = fabs(best[j] - s.global[j]);
          double       z     = 0;
          st                 = datamunge_random_normal(&rng, &z);
          if (st != DATAMUNGE_OK) goto done;
          point[j] = ps_clamp(ps_midpoint(best[j], s.global[j]) + width * (0.0 + 1.0 * z), 0.0, 1.0);
          continue;
        }
        if (rule == DATAMUNGE_OPTIM_SWARM_FULLY_INFORMED) {
          size_t neighbor = i >= radius ? i - radius : size - (radius - i);
          for (k = 0; k < neighborhood; ++k) {
            double u = 0;
            st       = ps_uniform(&rng, &u);
            if (st != DATAMUNGE_OK) goto done;
            direction += u * (s.best[neighbor * n + j] - point[j]) / (double)neighborhood;
            neighbor = (neighbor + 1) % size;
          }
        } else {
          double u = 0;
          st       = ps_uniform(&rng, &u);
          if (st != DATAMUNGE_OK) goto done;
          direction = u * (s.best[s.exemplars[i * n + j] * n + j] - point[j]);
        }
        velocity[j] = ps_clamp(fma(o->attraction, direction, o->inertia * velocity[j]), -o->velocity_limit,
                               o->velocity_limit);
        point[j]    = ps_clamp(point[j] + velocity[j], 0.0, 1.0);
      }
    }
    st = ps_update_personal(&s, count);
    if (st != DATAMUNGE_OK) goto done;
  }
  memcpy(coordinates, s.global_best, n * sizeof(double));
  *value = s.global_value;
done:
  datamunge_free(block);
  datamunge_free(counts);
  return st;
}

/** @brief Binary swarm objective wrapper state. */
typedef struct ps_binary {
  datamunge_optim_CategoricalObjective objective;
  void*                                user;
  size_t                               dimension, evaluations;
  size_t*                              record; /**< Global best bits. */
  double                               record_value;
} ps_binary;

static datamunge_status ps_binary_observe(ps_binary* b, const size_t* point, double* value) {
  DATAMUNGE_TRY(b->objective(b->user, point, b->dimension, value));
  if (!isfinite(*value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Binary swarm loss must be finite");
  ++b->evaluations;
  if (*value < b->record_value) {
    b->record_value = *value;
    memcpy(b->record, point, b->dimension * sizeof(size_t));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_binary_particle_swarm(datamunge_optim_CategoricalObjective objective, void* user,
                                                       size_t dimension,
                                                       const datamunge_optim_BinarySwarmOptions* o,
                                                       datamunge_optim_DiscreteDistributionResult* out) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  ps_binary                          b;
  size_t *                           bits = NULL, *best = NULL, size, i, j;
  double *                           velocity = NULL, *value = NULL;
  datamunge_status                   st = DATAMUNGE_OK;

  if (!objective || dimension == 0 || o->evaluations == 0 || o->population < 2 ||
      !(o->inertia >= 0 && o->inertia <= 1 && o->cognitive >= 0 && isfinite(o->cognitive) && o->social >= 0 &&
        isfinite(o->social) && o->velocity_limit > 0 && isfinite(o->velocity_limit)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid binary swarm domain or options");
  size = o->evaluations < o->population ? o->evaluations : o->population;
  if (dimension > SIZE_MAX / sizeof(double) / size - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "binary swarm: out of memory");
  bits     = (size_t*)datamunge_calloc(size * dimension, sizeof(size_t));
  best     = (size_t*)datamunge_calloc(size * dimension, sizeof(size_t));
  velocity = (double*)datamunge_calloc(size * dimension, sizeof(double));
  value    = (double*)datamunge_calloc(size, sizeof(double));
  b.record = (size_t*)datamunge_calloc(dimension, sizeof(size_t));
  if (!bits || !best || !velocity || !value || !b.record) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "binary swarm: out of memory");
    goto done;
  }
  b.objective    = objective;
  b.user         = user;
  b.dimension    = dimension;
  b.evaluations  = 0;
  b.record_value = INFINITY;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (i = 0; i < size; ++i) {
    size_t* p = bits + i * dimension;
    for (j = 0; j < dimension; ++j) {
      double u = 0;
      st       = ps_uniform(&rng, &u);
      if (st != DATAMUNGE_OK) goto done;
      p[j] = u < 0.5;
    }
    st = ps_binary_observe(&b, p, &value[i]);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(best + i * dimension, p, dimension * sizeof(size_t));
  }
  while (b.evaluations < o->evaluations) {
    const size_t left  = o->evaluations - b.evaluations;
    const size_t count = left < size ? left : size;
    for (i = 0; i < count; ++i) {
      size_t* p  = bits + i * dimension;
      size_t* pb = best + i * dimension;
      double* v  = velocity + i * dimension;
      for (j = 0; j < dimension; ++j) {
        const double bit = (double)p[j];
        double       u1 = 0, u2 = 0, u3 = 0, personal, social, positive, probability;
        st = ps_uniform(&rng, &u1);
        if (st != DATAMUNGE_OK) goto done;
        personal = o->cognitive * u1 * ((double)pb[j] - bit);
        st       = ps_uniform(&rng, &u2);
        if (st != DATAMUNGE_OK) goto done;
        social = o->social * u2 * ((double)b.record[j] - bit);
        v[j]   = (double)ps_clampl((long double)o->inertia * v[j] + personal + social,
                                   -(long double)o->velocity_limit, (long double)o->velocity_limit);
        positive    = exp(-fabs(v[j]));
        probability = v[j] >= 0 ? 1 / (1 + positive) : positive / (1 + positive);
        st          = ps_uniform(&rng, &u3);
        if (st != DATAMUNGE_OK) goto done;
        p[j] = u3 < probability;
      }
    }
    for (i = 0; i < count; ++i) {
      double val = 0;
      st         = ps_binary_observe(&b, bits + i * dimension, &val);
      if (st != DATAMUNGE_OK) goto done;
      if (val < value[i]) {
        value[i] = val;
        memcpy(best + i * dimension, bits + i * dimension, dimension * sizeof(size_t));
      }
    }
  }
  out->point       = b.record;
  out->dimension   = dimension;
  out->value       = b.record_value;
  out->evaluations = b.evaluations;
  b.record         = NULL;
done:
  datamunge_free(bits);
  datamunge_free(best);
  datamunge_free(velocity);
  datamunge_free(value);
  datamunge_free(b.record);
  return st;
}
