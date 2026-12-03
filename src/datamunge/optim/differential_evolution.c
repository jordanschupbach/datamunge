/** @file differential_evolution.c
 *  @brief Differential evolution generations (differential_evolution.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1) and uniform_u64(0, n - 1) for the crossover start dimension. */
#include "differential_evolution_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/differential_evolution.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_DEOptions datamunge_optim_DEOptions_default(void) {
  datamunge_optim_DEOptions o;
  o.population_size     = 50;
  o.max_generations     = 500;
  o.differential_weight = 0.8;
  o.crossover_rate      = 0.9;
  o.mutation_strategy   = datamunge_text_of("rand1");
  o.crossover_strategy  = datamunge_text_of("binomial");
  o.tolerance           = 1e-10;
  o.seed                = 42;
  return o;
}

/** @brief Parsed differential mutation rule. */
enum de_mutation { DE_RAND1, DE_BEST1, DE_CURRENT_TO_BEST1, DE_RAND2 };

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double de_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Whether @p t equals the NUL-terminated @p s. */
static int de_text_is(datamunge_text t, const char* s) {
  const size_t len = strlen(s);
  return t.size == len && (len == 0 || memcmp(t.data, s, len) == 0);
}

datamunge_status datamunge_optim_DifferentialEvolution_optimize(
    const datamunge_optim_DEOptions*         options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  enum de_mutation                   mutation;
  int                                exponential;
  size_t                             needed_distinct, pop_size, i, j, gen, best_idx, stagnant = 0;
  double                             prev_best, F;
  double *pop = NULL, *values = NULL, *mutant = NULL, *trial = NULL;

  if (n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentialEvolution::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentialEvolution::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "DifferentialEvolution::optimize: lower_bound must be < upper_bound in every dimension");

  if (de_text_is(options->mutation_strategy, "rand1")) mutation = DE_RAND1;
  else if (de_text_is(options->mutation_strategy, "best1")) mutation = DE_BEST1;
  else if (de_text_is(options->mutation_strategy, "current_to_best1")) mutation = DE_CURRENT_TO_BEST1;
  else if (de_text_is(options->mutation_strategy, "rand2")) mutation = DE_RAND2;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentialEvolution::optimize: unknown mutation_strategy '%.*s'",
                           (int)options->mutation_strategy.size, options->mutation_strategy.data);

  exponential = de_text_is(options->crossover_strategy, "exponential");
  if (!exponential && !de_text_is(options->crossover_strategy, "binomial"))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentialEvolution::optimize: crossover_strategy must be 'binomial' or 'exponential'");

  needed_distinct = mutation == DE_RAND2 ? 5 : (mutation == DE_CURRENT_TO_BEST1 ? 2 : 3);
  if (options->population_size < needed_distinct + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentialEvolution::optimize: population_size too small for the chosen mutation_strategy");

  pop_size = options->population_size;
  F        = options->differential_weight;
  if (pop_size > ((size_t)-1) / sizeof(double) / n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "DifferentialEvolution::optimize: out of memory");
  pop    = (double*)datamunge_alloc(pop_size * n * sizeof(double));
  values = (double*)datamunge_alloc(pop_size * sizeof(double));
  mutant = (double*)datamunge_alloc(n * sizeof(double));
  trial  = (double*)datamunge_alloc(n * sizeof(double));
  if (!pop || !values || !mutant || !trial) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "DifferentialEvolution::optimize: out of memory");
    goto done;
  }

  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  for (i = 0; i < pop_size; ++i)
    for (j = 0; j < n; ++j) {
      double u;
      status = datamunge_random_uniform01(&rng, &u);
      if (status != DATAMUNGE_OK) goto done;
      pop[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j) pop[j] = de_clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < pop_size; ++i) {
    status = function->evaluate(function->self, pop + i * n, n, &values[i]);
    if (status != DATAMUNGE_OK) goto done;
  }

  best_idx = 0;
  for (i = 1; i < pop_size; ++i)
    if (values[i] < values[best_idx]) best_idx = i;

  prev_best = values[best_idx];
  for (gen = 0; gen < options->max_generations; ++gen) {
    for (i = 0; i < pop_size; ++i) {
      size_t        idx[5];
      const double* xi = pop + i * n;
      double        trial_value;
      switch (mutation) {
        case DE_RAND1:
          status = datamunge_optim_random_distinct_indices(&rng, pop_size, i, 3, idx);
          if (status != DATAMUNGE_OK) goto done;
          for (j = 0; j < n; ++j)
            mutant[j] = pop[idx[0] * n + j] + F * (pop[idx[1] * n + j] - pop[idx[2] * n + j]);
          break;
        case DE_BEST1:
          status = datamunge_optim_random_distinct_indices(&rng, pop_size, i, 2, idx);
          if (status != DATAMUNGE_OK) goto done;
          for (j = 0; j < n; ++j)
            mutant[j] = pop[best_idx * n + j] + F * (pop[idx[0] * n + j] - pop[idx[1] * n + j]);
          break;
        case DE_CURRENT_TO_BEST1:
          status = datamunge_optim_random_distinct_indices(&rng, pop_size, i, 2, idx);
          if (status != DATAMUNGE_OK) goto done;
          for (j = 0; j < n; ++j)
            mutant[j] = xi[j] + F * (pop[best_idx * n + j] - xi[j]) +
                        F * (pop[idx[0] * n + j] - pop[idx[1] * n + j]);
          break;
        case DE_RAND2:
          status = datamunge_optim_random_distinct_indices(&rng, pop_size, i, 5, idx);
          if (status != DATAMUNGE_OK) goto done;
          for (j = 0; j < n; ++j)
            mutant[j] = pop[idx[0] * n + j] + F * (pop[idx[1] * n + j] - pop[idx[2] * n + j]) +
                        F * (pop[idx[3] * n + j] - pop[idx[4] * n + j]);
          break;
      }
      for (j = 0; j < n; ++j) mutant[j] = de_clamp(mutant[j], lower_bound[j], upper_bound[j]);

      memcpy(trial, xi, n * sizeof(double));
      if (exponential) {
        uint64_t start;
        size_t   count = 0;
        double   u;
        status = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(n - 1), &start);
        if (status != DATAMUNGE_OK) goto done;
        j = (size_t)start;
        do {
          trial[j] = mutant[j];
          j        = (j + 1) % n;
          ++count;
          status = datamunge_random_uniform01(&rng, &u);
          if (status != DATAMUNGE_OK) goto done;
        } while (u < options->crossover_rate && count < n);
      } else {
        uint64_t j_rand;
        status = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(n - 1), &j_rand);
        if (status != DATAMUNGE_OK) goto done;
        for (j = 0; j < n; ++j) {
          if (j == (size_t)j_rand) {
            trial[j] = mutant[j];
          } else {
            double u;
            status = datamunge_random_uniform01(&rng, &u);
            if (status != DATAMUNGE_OK) goto done;
            if (u < options->crossover_rate) trial[j] = mutant[j];
          }
        }
      }

      status = function->evaluate(function->self, trial, n, &trial_value);
      if (status != DATAMUNGE_OK) goto done;
      if (trial_value <= values[i]) {
        memcpy(pop + i * n, trial, n * sizeof(double));
        values[i] = trial_value;
        if (trial_value < values[best_idx]) best_idx = i;
      }
    }

    if (fabs(prev_best - values[best_idx]) < options->tolerance) {
      if (++stagnant > 20) break;
    } else {
      stagnant = 0;
    }
    prev_best = values[best_idx];
  }

  memcpy(coordinates, pop + best_idx * n, n * sizeof(double));
  *value = values[best_idx];

done:
  datamunge_free(pop);
  datamunge_free(values);
  datamunge_free(mutant);
  datamunge_free(trial);
  return status;
}
