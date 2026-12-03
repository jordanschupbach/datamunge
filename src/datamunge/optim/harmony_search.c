/** @file harmony_search.c
 *  @brief Harmony search (C port of the former harmony_search.cpp).
 *
 *  Draws use datamunge_random_uniform01 (std::uniform_real_distribution(0, 1)),
 *  datamunge_random_uniform (-1, 1) and datamunge_random_uniform_u64 (member index) on the
 *  MT19937-64 stream seeded with options.seed (the C++ <random> draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/harmony_search.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_HarmonySearchOptions datamunge_optim_HarmonySearchOptions_default(void) {
  datamunge_optim_HarmonySearchOptions o;
  o.population_size = 30;
  o.memory_consideration_rate = 0.9;
  o.pitch_adjustment_rate = 0.3;
  o.bandwidth_fraction = 0.05;
  o.max_iterations = 5000;
  o.tolerance = 1e-10;
  o.seed = 42;
  return o;
}

/** @brief std::clamp(v, lo, hi) as libstdc++ computes it: min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_optim_HarmonySearch_optimize(const datamunge_optim_HarmonySearchOptions* options,
                                                         const datamunge_optim_ArbitraryFunction* function,
                                                         double* coordinates, size_t n, const double* lower_bound,
                                                         size_t lower_size, const double* upper_bound,
                                                         size_t upper_size, double* value) {
  const datamunge_optim_HarmonySearchOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t P, i, j, best_idx, stagnant = 0, patience, iter;
  double *hm = NULL, *values, *bw, *best, *x_new;
  double best_value, prev_best;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HarmonySearch::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HarmonySearch::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "HarmonySearch::optimize: lower_bound must be < upper_bound in every dimension");
  if (o.population_size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HarmonySearch::optimize: population_size must be at least 2");
  if (!(o.memory_consideration_rate > 0.0 && o.memory_consideration_rate < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "HarmonySearch::optimize: memory_consideration_rate must be in (0, 1)");
  if (!(o.pitch_adjustment_rate >= 0.0 && o.pitch_adjustment_rate <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HarmonySearch::optimize: pitch_adjustment_rate must be in [0, 1]");
  if (!(o.bandwidth_fraction > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HarmonySearch::optimize: bandwidth_fraction must be positive");
  P = o.population_size;
  if (P > ((size_t)-1 / sizeof(double) - 3 * n) / (n + 1))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "HarmonySearch: out of memory");
  hm = (double*)datamunge_alloc((P * (n + 1) + 3 * n) * sizeof(double));
  if (!hm) return datamunge_error(DATAMUNGE_NO_MEMORY, "HarmonySearch: out of memory");
  values = hm + P * n;
  bw = values + P;
  best = bw + n;
  x_new = best + n;

  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  /* Harmony memory: the clamped caller point is member 0, the rest uniform in the box. */
  for (i = 0; i < P; ++i)
    for (j = 0; j < n; ++j) {
      double u = 0.0;
      if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
      hm[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j) {
    const double c = coordinates[j];
    hm[j] = clamp(c, lower_bound[j], upper_bound[j]);
  }
  for (i = 0; i < P; ++i)
    if ((st = function->evaluate(function->self, hm + i * n, n, &values[i])) != DATAMUNGE_OK) goto done;
  for (j = 0; j < n; ++j) bw[j] = o.bandwidth_fraction * (upper_bound[j] - lower_bound[j]);

  best_idx = 0;
  for (i = 1; i < P; ++i)
    if (values[i] < values[best_idx]) best_idx = i;
  memcpy(best, hm + best_idx * n, n * sizeof(double));
  best_value = values[best_idx];
  prev_best = best_value;
  /* One improvisation per iteration: scale the stagnation window by the memory size. */
  patience = 20 * P;

  for (iter = 0; iter < o.max_iterations; ++iter) {
    size_t d, w;
    double new_value = 0.0;
    for (d = 0; d < n; ++d) {
      double r1 = 0.0;
      if ((st = datamunge_random_uniform01(&source, &r1)) != DATAMUNGE_OK) goto done;
      if (r1 < o.memory_consideration_rate) {
        uint64_t m = 0;
        double r2 = 0.0;
        if ((st = datamunge_random_uniform_u64(&source, 0, (uint64_t)(P - 1), &m)) != DATAMUNGE_OK) goto done;
        x_new[d] = hm[(size_t)m * n + d];
        if ((st = datamunge_random_uniform01(&source, &r2)) != DATAMUNGE_OK) goto done;
        if (r2 < o.pitch_adjustment_rate) {
          double u = 0.0, z;
          if ((st = datamunge_random_uniform(&source, -1.0, 1.0, &u)) != DATAMUNGE_OK) goto done;
          x_new[d] += u * bw[d];
          z = x_new[d];
          x_new[d] = clamp(z, lower_bound[d], upper_bound[d]);
        }
      } else {
        double u = 0.0;
        if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
        x_new[d] = lower_bound[d] + u * (upper_bound[d] - lower_bound[d]);
      }
    }
    if ((st = function->evaluate(function->self, x_new, n, &new_value)) != DATAMUNGE_OK) goto done;
    w = 0;
    for (i = 1; i < P; ++i)
      if (values[i] > values[w]) w = i;
    if (new_value < values[w]) {
      memcpy(hm + w * n, x_new, n * sizeof(double));
      values[w] = new_value;
    }
    if (new_value < best_value) {
      best_value = new_value;
      memcpy(best, x_new, n * sizeof(double));
    }
    if (fabs(prev_best - best_value) < o.tolerance) {
      if (++stagnant > patience) break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
  }
  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(hm);
  return st;
}
