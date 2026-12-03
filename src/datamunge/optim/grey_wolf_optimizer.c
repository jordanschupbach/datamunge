/** @file grey_wolf_optimizer.c
 *  @brief Grey wolf optimizer (C port of the former grey_wolf_optimizer.cpp).
 *
 *  Uniform draws use datamunge_random_uniform01 on the MT19937-64 stream seeded with
 *  options.seed (the C++ std::uniform_real_distribution draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/grey_wolf_optimizer.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_GreyWolfOptimizerOptions datamunge_optim_GreyWolfOptimizerOptions_default(void) {
  datamunge_optim_GreyWolfOptimizerOptions o;
  o.population_size = 30;
  o.max_iterations = 500;
  o.tolerance = 1e-10;
  o.seed = 42;
  return o;
}

/** @brief std::clamp(v, lo, hi) as libstdc++ computes it: min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Indices of the three lowest values, in order [alpha, beta, delta] (linear scan). */
static void top_three(const double* values, size_t count, size_t best[3]) {
  size_t i, t;
  best[0] = 0;
  best[1] = 1;
  best[2] = 2;
  if (values[best[0]] > values[best[1]]) { t = best[0]; best[0] = best[1]; best[1] = t; }
  if (values[best[1]] > values[best[2]]) { t = best[1]; best[1] = best[2]; best[2] = t; }
  if (values[best[0]] > values[best[1]]) { t = best[0]; best[0] = best[1]; best[1] = t; }
  for (i = 3; i < count; ++i) {
    const double v = values[i];
    if (v < values[best[0]]) {
      best[2] = best[1];
      best[1] = best[0];
      best[0] = i;
    } else if (v < values[best[1]]) {
      best[2] = best[1];
      best[1] = i;
    } else if (v < values[best[2]]) {
      best[2] = i;
    }
  }
}

datamunge_status datamunge_optim_GreyWolfOptimizer_optimize(const datamunge_optim_GreyWolfOptimizerOptions* options,
                                                              const datamunge_optim_ArbitraryFunction* function,
                                                              double* coordinates, size_t n, const double* lower_bound,
                                                              size_t lower_size, const double* upper_bound,
                                                              size_t upper_size, double* value) {
  const datamunge_optim_GreyWolfOptimizerOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t P, w, j, t, best_idx, stagnant = 0;
  double *base = NULL, *positions, *new_positions, *values, *best;
  double best_value, prev_best;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GreyWolfOptimizer::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "GreyWolfOptimizer::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "GreyWolfOptimizer::optimize: lower_bound must be < upper_bound in every dimension");
  if (o.population_size < 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GreyWolfOptimizer::optimize: population_size must be at least 4");
  P = o.population_size;
  if (P > ((size_t)-1 / sizeof(double) - n) / (2 * n + 1))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GreyWolfOptimizer: out of memory");
  base = (double*)datamunge_alloc((P * (2 * n + 1) + n) * sizeof(double));
  if (!base) return datamunge_error(DATAMUNGE_NO_MEMORY, "GreyWolfOptimizer: out of memory");
  positions = base;
  new_positions = positions + P * n;
  values = base + 2 * P * n;
  best = values + P;

  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  for (w = 0; w < P; ++w)
    for (j = 0; j < n; ++j) {
      const double range = upper_bound[j] - lower_bound[j];
      double u = 0.0;
      if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
      positions[w * n + j] = lower_bound[j] + u * range;
    }
  for (j = 0; j < n; ++j) {
    const double c = coordinates[j];
    positions[j] = clamp(c, lower_bound[j], upper_bound[j]);
  }
  for (w = 0; w < P; ++w)
    if ((st = function->evaluate(function->self, positions + w * n, n, &values[w])) != DATAMUNGE_OK) goto done;

  best_idx = 0;
  for (w = 1; w < P; ++w)
    if (values[w] < values[best_idx]) best_idx = w;
  memcpy(best, positions + best_idx * n, n * sizeof(double));
  best_value = values[best_idx];
  prev_best = best_value;

  for (t = 0; t < o.max_iterations; ++t) {
    size_t leaders[3];
    const double a = 2.0 - 2.0 * (double)t / (double)o.max_iterations;
    double* swap;
    top_three(values, P, leaders);
    for (w = 0; w < P; ++w) {
      const double* x_w = positions + w * n;
      for (j = 0; j < n; ++j) {
        double pull_sum = 0.0, z;
        int l;
        for (l = 0; l < 3; ++l) {
          const double* leader = positions + leaders[l] * n;
          double r1 = 0.0, r2 = 0.0, a_coef, c_coef, d;
          if ((st = datamunge_random_uniform01(&source, &r1)) != DATAMUNGE_OK) goto done;
          if ((st = datamunge_random_uniform01(&source, &r2)) != DATAMUNGE_OK) goto done;
          a_coef = 2.0 * a * r1 - a;
          c_coef = 2.0 * r2;
          d = fabs(c_coef * leader[j] - x_w[j]);
          pull_sum += leader[j] - a_coef * d;
        }
        z = pull_sum / 3.0;
        new_positions[w * n + j] = clamp(z, lower_bound[j], upper_bound[j]);
      }
    }
    swap = positions;
    positions = new_positions;
    new_positions = swap;
    for (w = 0; w < P; ++w) {
      if ((st = function->evaluate(function->self, positions + w * n, n, &values[w])) != DATAMUNGE_OK) goto done;
      if (values[w] < best_value) {
        best_value = values[w];
        memcpy(best, positions + w * n, n * sizeof(double));
      }
    }
    if (fabs(prev_best - best_value) < o.tolerance) {
      if (++stagnant > 20) break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
  }
  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(base);
  return st;
}
