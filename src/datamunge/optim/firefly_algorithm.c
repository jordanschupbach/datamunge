/** @file firefly_algorithm.c
 *  @brief Firefly algorithm sweeps (firefly_algorithm.h).
 *
 *  Replaces std::uniform_real_distribution(0, 1) with the library uniform01() sampler. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/firefly_algorithm.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_FireflyAlgorithmOptions datamunge_optim_FireflyAlgorithmOptions_default(void) {
  datamunge_optim_FireflyAlgorithmOptions o = {30, 1.0, 1.0, 0.2, 0.97, 300, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Squared Euclidean distance of two n-vectors. */
static double squared_distance(const double* a, const double* b, size_t n) {
  double total = 0.0;
  size_t d;
  for (d = 0; d < n; ++d) {
    const double diff = a[d] - b[d];
    total += diff * diff;
  }
  return total;
}

datamunge_status datamunge_optim_FireflyAlgorithm_optimize(
    const datamunge_optim_FireflyAlgorithmOptions* options,
    const datamunge_optim_ArbitraryFunction*       function,
    double*                                        coordinates,
    size_t                                         n,
    const double*                                  lower_bound,
    size_t                                         lower_size,
    const double*                                  upper_bound,
    size_t                                         upper_size,
    double*                                        value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t                             pop, i, j, d, iter, best_idx, stagnant = 0;
  double                             alpha, best_value, prev_best;
  double *positions = NULL, *values = NULL, *snapshot_positions = NULL, *snapshot_values = NULL,
         *best = NULL;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "FireflyAlgorithm::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "FireflyAlgorithm::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: population_size must be at least 2");
  if (!(options->attractiveness_at_zero > 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: attractiveness_at_zero must be positive");
  if (!(options->light_absorption >= 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: light_absorption must be non-negative");
  if (!(options->randomization_step >= 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: randomization_step must be non-negative");
  if (!(options->randomization_decay > 0.0 && options->randomization_decay <= 1.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "FireflyAlgorithm::optimize: randomization_decay must be in (0, 1]");

  pop = options->population_size;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  if (n > ((size_t)-1) / sizeof(double) / pop)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "FireflyAlgorithm: out of memory");
  positions          = (double*)datamunge_calloc(pop, n * sizeof(double));
  snapshot_positions = (double*)datamunge_calloc(pop, n * sizeof(double));
  values             = (double*)datamunge_calloc(pop, sizeof(double));
  snapshot_values    = (double*)datamunge_calloc(pop, sizeof(double));
  best               = (double*)datamunge_calloc(n, sizeof(double));
  if (!positions || !snapshot_positions || !values || !snapshot_values || !best) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "FireflyAlgorithm: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (i = 0; i < pop; ++i)
    for (j = 0; j < n; ++j) {
      double u = 0.0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      positions[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  /* The caller's clamped guess is firefly 0. */
  for (j = 0; j < n; ++j)
    positions[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < pop; ++i)
    TRY_(function->evaluate(function->self, positions + i * n, n, &values[i]));

  best_idx = 0;
  for (i = 1; i < pop; ++i)
    if (values[i] < values[best_idx])
      best_idx = i;
  memcpy(best, positions + best_idx * n, n * sizeof(double));
  best_value = values[best_idx];
  alpha      = options->randomization_step;
  prev_best  = best_value;

  for (iter = 0; iter < options->max_iterations; ++iter) {
    /* Every pairwise move this sweep reads the positions and values at its start. */
    memcpy(snapshot_positions, positions, pop * n * sizeof(double));
    memcpy(snapshot_values, values, pop * sizeof(double));
    for (i = 0; i < pop; ++i) {
      for (j = 0; j < pop; ++j) {
        if (i == j)
          continue;
        if (snapshot_values[j] < snapshot_values[i]) {
          const double* si = snapshot_positions + i * n;
          const double* sj = snapshot_positions + j * n;
          const double  r2 = squared_distance(si, sj, n);
          const double  beta =
              options->attractiveness_at_zero * exp(-options->light_absorption * r2);
          for (d = 0; d < n; ++d) {
            double u = 0.0;
            TRY_(datamunge_random_uniform01(&rng, &u));
            positions[i * n + d] += beta * (sj[d] - si[d]) + alpha * (u - 0.5);
            positions[i * n + d] = clamp(positions[i * n + d], lower_bound[d], upper_bound[d]);
          }
        }
      }
    }
    for (i = 0; i < pop; ++i) {
      TRY_(function->evaluate(function->self, positions + i * n, n, &values[i]));
      if (values[i] < best_value) {
        best_value = values[i];
        memcpy(best, positions + i * n, n * sizeof(double));
      }
    }
    alpha *= options->randomization_decay;
    if (fabs(prev_best - best_value) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
  }
#undef TRY_

  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(positions);
  datamunge_free(snapshot_positions);
  datamunge_free(values);
  datamunge_free(snapshot_values);
  datamunge_free(best);
  return status;
}
