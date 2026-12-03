/** @file pso.c
 *  @brief Particle swarm optimization (C port of the former pso.cpp).
 *
 *  Uniform draws use datamunge_random_uniform01 on the MT19937-64 stream seeded with
 *  options.seed (the C++ std::uniform_real_distribution draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/pso.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_PSOOptions datamunge_optim_PSOOptions_default(void) {
  datamunge_optim_PSOOptions o;
  o.population_size = 40;
  o.max_iterations = 1000;
  o.inertia_weight = 0.7298;
  o.cognitive_coefficient = 1.49618;
  o.social_coefficient = 1.49618;
  o.topology = DATAMUNGE_OPTIM_PSO_GLOBAL;
  o.ring_neighbors = 2;
  o.inertia_strategy = DATAMUNGE_OPTIM_PSO_CONSTANT;
  o.final_inertia_weight = 0.4;
  o.tolerance = 1e-10;
  o.seed = 42;
  return o;
}

/** @brief std::clamp(v, lo, hi) as libstdc++ computes it: min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_optim_PSO_optimize(const datamunge_optim_PSOOptions* options,
                                              const datamunge_optim_ArbitraryFunction* function, double* coordinates,
                                              size_t n, const double* lower_bound, size_t lower_size,
                                              const double* upper_bound, size_t upper_size, double* value) {
  const datamunge_optim_PSOOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t P, i, j, global_best_idx, stagnant = 0, iter;
  int ring, linear_decay;
  double *position = NULL, *velocity, *best_position, *best_value, *val, *global_best_position;
  double global_best_value, prev_best;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PSO::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PSO::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "PSO::optimize: lower_bound must be < upper_bound in every dimension");
  if (o.population_size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PSO::optimize: population_size must be at least 2");
  ring = o.topology == DATAMUNGE_OPTIM_PSO_RING;
  if (!ring && o.topology != DATAMUNGE_OPTIM_PSO_GLOBAL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PSO::optimize: topology must be 'global' or 'ring'");
  linear_decay = o.inertia_strategy == DATAMUNGE_OPTIM_PSO_LINEAR_DECAY;
  if (!linear_decay && o.inertia_strategy != DATAMUNGE_OPTIM_PSO_CONSTANT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "PSO::optimize: inertia_strategy must be 'constant' or 'linear_decay'");
  P = o.population_size;
  if (P > ((size_t)-1 / sizeof(double) - n) / (3 * n + 2))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "PSO: out of memory");
  position = (double*)datamunge_alloc((P * (3 * n + 2) + n) * sizeof(double));
  if (!position) return datamunge_error(DATAMUNGE_NO_MEMORY, "PSO: out of memory");
  velocity = position + P * n;
  best_position = velocity + P * n;
  best_value = best_position + P * n;
  val = best_value + P;
  global_best_position = val + P;

  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  for (i = 0; i < P; ++i) {
    double* x = position + i * n;
    double* v = velocity + i * n;
    for (j = 0; j < n; ++j) {
      const double range = upper_bound[j] - lower_bound[j];
      double u = 0.0;
      if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
      x[j] = lower_bound[j] + u * range;
      if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
      v[j] = (u - 0.5) * range * 0.1;
    }
    if ((st = function->evaluate(function->self, x, n, &val[i])) != DATAMUNGE_OK) goto done;
    memcpy(best_position + i * n, x, n * sizeof(double));
    best_value[i] = val[i];
  }
  /* Seed the caller's initial guess as one particle. */
  for (j = 0; j < n; ++j) {
    const double c = coordinates[j];
    position[j] = clamp(c, lower_bound[j], upper_bound[j]);
  }
  if ((st = function->evaluate(function->self, position, n, &val[0])) != DATAMUNGE_OK) goto done;
  memcpy(best_position, position, n * sizeof(double));
  best_value[0] = val[0];

  global_best_idx = 0;
  for (i = 1; i < P; ++i)
    if (best_value[i] < best_value[global_best_idx]) global_best_idx = i;
  global_best_value = best_value[global_best_idx];
  memcpy(global_best_position, best_position + global_best_idx * n, n * sizeof(double));
  prev_best = global_best_value;

  for (iter = 0; iter < o.max_iterations; ++iter) {
    const double w =
        linear_decay
            ? o.inertia_weight + (o.final_inertia_weight - o.inertia_weight) *
                                     ((double)iter / (double)(o.max_iterations > 1 ? o.max_iterations - 1 : 1))
            : o.inertia_weight;
    for (i = 0; i < P; ++i) {
      const double* attractor = global_best_position;
      double* x = position + i * n;
      double* v = velocity + i * n;
      double* pb = best_position + i * n;
      if (ring) {
        size_t best_neighbor = i, d;
        for (d = 1; d <= o.ring_neighbors; ++d) {
          const size_t left = (i + P - (d % P)) % P;
          const size_t right = (i + d) % P;
          if (best_value[left] < best_value[best_neighbor]) best_neighbor = left;
          if (best_value[right] < best_value[best_neighbor]) best_neighbor = right;
        }
        attractor = best_position + best_neighbor * n;
      }
      for (j = 0; j < n; ++j) {
        double r1 = 0.0, r2 = 0.0;
        if ((st = datamunge_random_uniform01(&source, &r1)) != DATAMUNGE_OK) goto done;
        if ((st = datamunge_random_uniform01(&source, &r2)) != DATAMUNGE_OK) goto done;
        v[j] = w * v[j] + o.cognitive_coefficient * r1 * (pb[j] - x[j]) +
               o.social_coefficient * r2 * (attractor[j] - x[j]);
        x[j] += v[j];
        if (x[j] < lower_bound[j]) {
          x[j] = lower_bound[j];
          v[j] = 0.0;
        } else if (x[j] > upper_bound[j]) {
          x[j] = upper_bound[j];
          v[j] = 0.0;
        }
      }
      if ((st = function->evaluate(function->self, x, n, &val[i])) != DATAMUNGE_OK) goto done;
      if (val[i] < best_value[i]) {
        best_value[i] = val[i];
        memcpy(pb, x, n * sizeof(double));
        if (val[i] < global_best_value) {
          global_best_value = val[i];
          memcpy(global_best_position, x, n * sizeof(double));
        }
      }
    }
    if (fabs(prev_best - global_best_value) < o.tolerance) {
      if (++stagnant > 20) break;
    } else {
      stagnant = 0;
    }
    prev_best = global_best_value;
  }
  memcpy(coordinates, global_best_position, n * sizeof(double));
  *value = global_best_value;
done:
  datamunge_free(position);
  return st;
}
