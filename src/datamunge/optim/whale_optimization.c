/** @file whale_optimization.c
 *  @brief Whale Optimization Algorithm (whale_optimization.h).
 *
 *  Replaces std::uniform_real_distribution(0, 1) / (-1, 1) and std::uniform_int_distribution
 *  with the library uniform01(), uniform() and uniform_u64() samplers. */
#include <datamunge/optim/whale_optimization.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief pi, as M_PI. */
#define WHALE_PI 3.14159265358979323846

datamunge_optim_WhaleOptimizationOptions datamunge_optim_WhaleOptimizationOptions_default(void) {
  datamunge_optim_WhaleOptimizationOptions o = {30, 1.0, 500, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as libstdc++ computes it: min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Index of the first smallest value. */
static size_t best_index(const double* values, size_t count) {
  size_t b = 0, i;
  for (i = 1; i < count; ++i)
    if (values[i] < values[b]) b = i;
  return b;
}

datamunge_status datamunge_optim_WhaleOptimization_optimize(const datamunge_optim_WhaleOptimizationOptions* options,
                                                            const datamunge_optim_ArbitraryFunction* function,
                                                            double* coordinates, size_t n, const double* lower_bound,
                                                            size_t lower_size, const double* upper_bound,
                                                            size_t upper_size, double* value) {
  datamunge_status status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  size_t pop, i, j, d, t, stagnant = 0;
  double best_value, prev_best;
  double *pos = NULL, *new_pos = NULL, *val = NULL, *new_val = NULL, *best = NULL, *a_vec = NULL, *c_vec = NULL;

  if (n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "WhaleOptimization::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "WhaleOptimization::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "WhaleOptimization::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "WhaleOptimization::optimize: population_size must be at least 2");
  if (!(options->spiral_constant > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "WhaleOptimization::optimize: spiral_constant must be positive");

  pop = options->population_size;
  if (n > ((size_t)-1) / sizeof(double) / pop)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "WhaleOptimization: out of memory");
  pos = (double*)datamunge_calloc(pop, n * sizeof(double));
  new_pos = (double*)datamunge_calloc(pop, n * sizeof(double));
  val = (double*)datamunge_calloc(pop, sizeof(double));
  new_val = (double*)datamunge_calloc(pop, sizeof(double));
  best = (double*)datamunge_calloc(n, sizeof(double));
  a_vec = (double*)datamunge_calloc(n, sizeof(double));
  c_vec = (double*)datamunge_calloc(n, sizeof(double));
  if (!pos || !new_pos || !val || !new_val || !best || !a_vec || !c_vec) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "WhaleOptimization: out of memory");
    goto done;
  }
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  /* Initialize the population uniformly within bounds; whale 0 is seeded with the caller's guess. */
  for (i = 0; i < pop; ++i)
    for (j = 0; j < n; ++j) {
      double u;
      if ((status = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
      pos[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j) pos[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);

  for (i = 0; i < pop; ++i)
    if ((status = function->evaluate(function->self, pos + i * n, n, &val[i])) != DATAMUNGE_OK) goto done;

  {
    const size_t init_best = best_index(val, pop);
    memcpy(best, pos + init_best * n, n * sizeof(double));
    best_value = val[init_best];
  }
  prev_best = best_value;

  for (t = 0; t < options->max_iterations; ++t) {
    const double a = 2.0 - 2.0 * (double)t / (double)options->max_iterations;
    const double* x_star = pos + best_index(val, pop) * n;
    double* swap;

    for (i = 0; i < pop; ++i) {
      const double* x = pos + i * n;
      double* x_new = new_pos + i * n;
      double p, v;
      if ((status = datamunge_random_uniform01(&rng, &p)) != DATAMUNGE_OK) goto done;

      if (p < 0.5) {
        double norm_a = 0.0;
        for (d = 0; d < n; ++d) {
          double r1, r2;
          if ((status = datamunge_random_uniform01(&rng, &r1)) != DATAMUNGE_OK) goto done;
          if ((status = datamunge_random_uniform01(&rng, &r2)) != DATAMUNGE_OK) goto done;
          a_vec[d] = 2.0 * a * r1 - a;
          c_vec[d] = 2.0 * r2;
        }
        for (d = 0; d < n; ++d) norm_a += a_vec[d] * a_vec[d];
        norm_a = sqrt(norm_a);

        if (norm_a < 1.0) {
          /* Encircling prey. */
          for (d = 0; d < n; ++d) {
            const double dist = fabs(c_vec[d] * x_star[d] - x[d]);
            x_new[d] = x_star[d] - a_vec[d] * dist;
          }
        } else {
          /* Search for prey: move toward a random other whale. */
          uint64_t r;
          const double* x_rand;
          if ((status = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(pop - 1), &r)) != DATAMUNGE_OK) goto done;
          x_rand = pos + (size_t)r * n;
          for (d = 0; d < n; ++d) {
            const double dist = fabs(c_vec[d] * x_rand[d] - x[d]);
            x_new[d] = x_rand[d] - a_vec[d] * dist;
          }
        }
      } else {
        /* Bubble-net attacking: logarithmic spiral toward x_star. */
        double l;
        if ((status = datamunge_random_uniform(&rng, -1.0, 1.0, &l)) != DATAMUNGE_OK) goto done;
        for (d = 0; d < n; ++d) {
          const double dist_prime = fabs(x_star[d] - x[d]);
          x_new[d] = dist_prime * exp(options->spiral_constant * l) * cos(2.0 * WHALE_PI * l) + x_star[d];
        }
      }

      for (d = 0; d < n; ++d) x_new[d] = clamp(x_new[d], lower_bound[d], upper_bound[d]);
      if ((status = function->evaluate(function->self, x_new, n, &v)) != DATAMUNGE_OK) goto done;

      if (v < best_value) {
        best_value = v;
        memcpy(best, x_new, n * sizeof(double));
      }
      new_val[i] = v;
    }

    swap = pos;
    pos = new_pos;
    new_pos = swap;
    swap = val;
    val = new_val;
    new_val = swap;

    if (fabs(prev_best - best_value) < options->tolerance) {
      if (++stagnant > 20) break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
  }

  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;

done:
  datamunge_free(pos);
  datamunge_free(new_pos);
  datamunge_free(val);
  datamunge_free(new_val);
  datamunge_free(best);
  datamunge_free(a_vec);
  datamunge_free(c_vec);
  return status;
}
