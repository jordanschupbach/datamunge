/** @file randomized_block_coordinate_descent.c
 *  @brief Randomized block coordinate descent with Armijo backtracking (C port of the former
 *         randomized_block_coordinate_descent.cpp).
 *
 *  The coordinate shuffle is a Fisher-Yates pass over datamunge_random_uniform_u64 on the
 *  MT19937-64 stream seeded with options.seed (the C++ std::shuffle draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/randomized_block_coordinate_descent.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_RandomizedBlockCoordinateDescentOptions
datamunge_optim_RandomizedBlockCoordinateDescentOptions_default(void) {
  datamunge_optim_RandomizedBlockCoordinateDescentOptions o;
  o.block_size = 1;
  o.step_size = 1.0;
  o.max_iterations = 1000;
  o.tolerance = 1e-8;
  o.armijo_c1 = 1e-4;
  o.backtracking_factor = 0.5;
  o.max_line_search_trials = 30;
  o.seed = 42;
  return o;
}

/** @brief Gradient at @p x (at least @p n entries): copies the first @p n and, when @p sq is
 *         not NULL, returns the sum of squares of every returned entry. */
static datamunge_status gradient_into(const datamunge_optim_DifferentiableFunction* f, const double* x, size_t n,
                                      double* out, double* sq) {
  const double* g = NULL;
  size_t size = 0, j;
  DATAMUNGE_TRY(datamunge_optim_call_vector(f->gradient, f->self, x, n, "DifferentiableFunction::gradient", &g, &size));
  if (n) memcpy(out, g, n * sizeof(double));
  if (sq) {
    double s = 0.0;
    for (j = 0; j < size; ++j) s += g[j] * g[j];
    *sq = s;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_RandomizedBlockCoordinateDescent_optimize(
    const datamunge_optim_RandomizedBlockCoordinateDescentOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n,
    double* value) {
  const datamunge_optim_RandomizedBlockCoordinateDescentOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t* order = NULL;
  double *gradient = NULL, *original;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t epoch, j;
  if (o.block_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomizedBlockCoordinateDescent: block_size must be positive");
  if (o.step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomizedBlockCoordinateDescent: step_size must be positive");
  if (o.tolerance < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomizedBlockCoordinateDescent: tolerance must be non-negative");
  if (o.armijo_c1 <= 0.0 || o.armijo_c1 >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomizedBlockCoordinateDescent: armijo_c1 must be in (0, 1)");
  if (o.backtracking_factor <= 0.0 || o.backtracking_factor >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "RandomizedBlockCoordinateDescent: backtracking_factor must be in (0, 1)");
  order = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  gradient = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!order || !gradient) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "RandomizedBlockCoordinateDescent: out of memory");
    goto done;
  }
  original = gradient + n;
  for (j = 0; j < n; ++j) order[j] = j;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;

  for (epoch = 0; epoch < o.max_iterations; ++epoch) {
    size_t begin, i;
    double norm_sq = 0.0;
    for (i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
      uint64_t pick = 0;
      size_t t;
      if ((st = datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick)) != DATAMUNGE_OK) goto done;
      t = order[i - 1];
      order[i - 1] = order[(size_t)pick];
      order[(size_t)pick] = t;
    }
    for (begin = 0; begin < n; begin += o.block_size) {
      const size_t end = n - begin < o.block_size ? n : begin + o.block_size;
      double block_norm_sq = 0.0, step = o.step_size;
      size_t k, trial;
      int accepted = 0;
      if ((st = gradient_into(function, coordinates, n, gradient, NULL)) != DATAMUNGE_OK) goto done;
      for (k = begin; k < end; ++k) block_norm_sq += gradient[order[k]] * gradient[order[k]];
      if (block_norm_sq <= o.tolerance * o.tolerance) continue;

      memcpy(original, coordinates, n * sizeof(double));
      for (trial = 0; trial < o.max_line_search_trials; ++trial) {
        double candidate = 0.0;
        memcpy(coordinates, original, n * sizeof(double));
        for (k = begin; k < end; ++k) {
          const size_t jj = order[k];
          coordinates[jj] -= step * gradient[jj];
        }
        if ((st = function->evaluate(function->self, coordinates, n, &candidate)) != DATAMUNGE_OK) goto done;
        if (candidate <= result - o.armijo_c1 * step * block_norm_sq) {
          result = candidate;
          accepted = 1;
          break;
        }
        step *= o.backtracking_factor;
      }
      if (!accepted) memcpy(coordinates, original, n * sizeof(double));
    }
    if ((st = gradient_into(function, coordinates, n, gradient, &norm_sq)) != DATAMUNGE_OK) goto done;
    if (sqrt(norm_sq) <= o.tolerance) break;
  }
  *value = result;
done:
  datamunge_free(order);
  datamunge_free(gradient);
  return st;
}
