/** @file artificial_bee_colony.c
 *  @brief Artificial Bee Colony phases (artificial_bee_colony.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1), -1 + 2 * uniform01() for U(-1, 1), uniform_u64() for indices, and a
 *  cumulative-weight roulette for std::discrete_distribution. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/artificial_bee_colony.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_ArtificialBeeColonyOptions datamunge_optim_ArtificialBeeColonyOptions_default(
    void) {
  datamunge_optim_ArtificialBeeColonyOptions o = {40, 0, 500, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Index drawn with probability proportional to @p weights: the first i whose running
 *         sum exceeds uniform01() * total (the last index if none does). */
static datamunge_status
roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0.0, u = 0.0, acc = 0.0;
  size_t i;
  for (i = 0; i < size; ++i)
    total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (i = 0; i < size; ++i) {
    acc += weights[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

/** @brief Shared run state. */
typedef struct Colony {
  const datamunge_optim_ArbitraryFunction* function;
  datamunge_random_Source                  rng;
  size_t                                   n, pop_size;
  const double *                           lower, *upper;
  double *                                 pop, *values, *best, *candidate;
  size_t*                                  trial;
  double                                   best_value;
} Colony;

/** @brief A random population index other than @p i. */
static datamunge_status random_other(Colony* c, size_t i, size_t* out) {
  uint64_t k = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&c->rng, 0, c->pop_size - 1, &k));
  while (k == i)
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&c->rng, 0, c->pop_size - 1, &k));
  *out = (size_t)k;
  return DATAMUNGE_OK;
}

/** @brief Perturbs source @p i along one random dimension toward a random other source and
 *         keeps the candidate greedily (employed and onlooker phases). */
static datamunge_status explore(Colony* c, size_t i) {
  const size_t n  = c->n;
  double*      xi = c->pop + i * n;
  uint64_t     j  = 0;
  size_t       k  = 0;
  double       u = 0.0, phi, fv = 0.0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&c->rng, 0, n - 1, &j));
  DATAMUNGE_TRY(random_other(c, i, &k));
  DATAMUNGE_TRY(datamunge_random_uniform01(&c->rng, &u));
  phi = -1.0 + u * (1.0 - -1.0);
  memcpy(c->candidate, xi, n * sizeof(double));
  c->candidate[j] = xi[j] + phi * (xi[j] - c->pop[k * n + j]);
  c->candidate[j] = clamp(c->candidate[j], c->lower[j], c->upper[j]);
  DATAMUNGE_TRY(c->function->evaluate(c->function->self, c->candidate, n, &fv));
  if (fv < c->values[i]) {
    memcpy(xi, c->candidate, n * sizeof(double));
    c->values[i] = fv;
    c->trial[i]  = 0;
  } else {
    ++c->trial[i];
  }
  if (c->values[i] < c->best_value) {
    c->best_value = c->values[i];
    memcpy(c->best, xi, n * sizeof(double));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_ArtificialBeeColony_optimize(
    const datamunge_optim_ArtificialBeeColonyOptions* options,
    const datamunge_optim_ArbitraryFunction*          function,
    double*                                           coordinates,
    size_t                                            n,
    const double*                                     lower_bound,
    size_t                                            lower_size,
    const double*                                     upper_bound,
    size_t                                            upper_size,
    double*                                           value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  Colony                             c;
  double*                            fitness = NULL;
  size_t                             pop_size, limit, i, j, gen, b, best_idx, stagnant = 0;
  double                             prev_best;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ArtificialBeeColony::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "ArtificialBeeColony::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "ArtificialBeeColony::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "ArtificialBeeColony::optimize: population_size must be at least 2");

  pop_size = options->population_size;
  limit    = options->abandonment_limit == 0 ? pop_size * n : options->abandonment_limit;
  memset(&c, 0, sizeof c);
  c.function = function;
  c.n        = n;
  c.pop_size = pop_size;
  c.lower    = lower_bound;
  c.upper    = upper_bound;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  c.rng = datamunge_random_MersenneTwister64_source(&engine);

  if (n > ((size_t)-1) / sizeof(double) / pop_size)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ArtificialBeeColony: out of memory");
  c.pop       = (double*)datamunge_calloc(pop_size, n * sizeof(double));
  c.values    = (double*)datamunge_calloc(pop_size, sizeof(double));
  c.best      = (double*)datamunge_calloc(n, sizeof(double));
  c.candidate = (double*)datamunge_calloc(n, sizeof(double));
  c.trial     = (size_t*)datamunge_calloc(pop_size, sizeof(size_t));
  fitness     = (double*)datamunge_calloc(pop_size, sizeof(double));
  if (!c.pop || !c.values || !c.best || !c.candidate || !c.trial || !fitness) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "ArtificialBeeColony: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  /* Food sources uniform in the box; source 0 is the caller's clamped guess. */
  for (i = 0; i < pop_size; ++i)
    for (j = 0; j < n; ++j) {
      double u = 0.0;
      TRY_(datamunge_random_uniform01(&c.rng, &u));
      c.pop[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j)
    c.pop[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < pop_size; ++i)
    TRY_(function->evaluate(function->self, c.pop + i * n, n, &c.values[i]));

  best_idx = 0;
  for (i = 1; i < pop_size; ++i)
    if (c.values[i] < c.values[best_idx])
      best_idx = i;
  memcpy(c.best, c.pop + best_idx * n, n * sizeof(double));
  c.best_value = c.values[best_idx];
  prev_best    = c.best_value;

  for (gen = 0; gen < options->max_generations; ++gen) {
    /* 1. Employed bees. */
    for (i = 0; i < pop_size; ++i)
      TRY_(explore(&c, i));
    /* 2. Minimization fitness: lower objective, higher fitness. */
    for (i = 0; i < pop_size; ++i)
      fitness[i] = c.values[i] >= 0.0 ? 1.0 / (1.0 + c.values[i]) : 1.0 + fabs(c.values[i]);
    /* 3. Onlookers choose sources by roulette. */
    for (b = 0; b < pop_size; ++b) {
      size_t chosen = 0;
      TRY_(roulette(&c.rng, fitness, pop_size, &chosen));
      TRY_(explore(&c, chosen));
    }
    /* 4. Scouts replace exhausted sources. */
    for (i = 0; i < pop_size; ++i) {
      if (c.trial[i] > limit) {
        for (j = 0; j < n; ++j) {
          double u = 0.0;
          TRY_(datamunge_random_uniform01(&c.rng, &u));
          c.pop[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
        }
        TRY_(function->evaluate(function->self, c.pop + i * n, n, &c.values[i]));
        c.trial[i] = 0;
        if (c.values[i] < c.best_value) {
          c.best_value = c.values[i];
          memcpy(c.best, c.pop + i * n, n * sizeof(double));
        }
      }
    }
    /* Stop after 20 generations without improvement of the best-ever value. */
    if (fabs(prev_best - c.best_value) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best = c.best_value;
  }
#undef TRY_

  memcpy(coordinates, c.best, n * sizeof(double));
  *value = c.best_value;
done:
  datamunge_free(c.pop);
  datamunge_free(c.values);
  datamunge_free(c.best);
  datamunge_free(c.candidate);
  datamunge_free(c.trial);
  datamunge_free(fitness);
  return status;
}
