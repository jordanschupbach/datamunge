/** @file nesterov_accelerated_gradient.c
 *  @brief Nesterov accelerated gradient loop (C port of the former nesterov_accelerated_gradient.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/nesterov_accelerated_gradient.h>

#include <math.h>
#include <string.h>

datamunge_optim_NesterovAcceleratedGradientOptions datamunge_optim_NesterovAcceleratedGradientOptions_default(void) {
  datamunge_optim_NesterovAcceleratedGradientOptions o;
  o.step_size = 0.01;
  o.momentum = 0.9;
  o.max_iterations = 10000;
  o.tolerance = 1e-8;
  return o;
}

/** @brief Copies the first @p n entries of the gradient at @p x (at least @p n required). */
static datamunge_status gradient_into(datamunge_optim_VectorFn fn, void* self, const double* x, size_t n, double* out) {
  const double* g = NULL;
  DATAMUNGE_TRY(datamunge_optim_call_vector(fn, self, x, n, "DifferentiableFunction::gradient", &g, NULL));
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_NesterovAcceleratedGradient_optimize(
    const datamunge_optim_NesterovAcceleratedGradientOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n,
    double* value) {
  const datamunge_optim_NesterovAcceleratedGradientOptions o = *options;
  double *previous, *look_ahead, *gradient, *next;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t iteration, j;
  if (o.step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NesterovAcceleratedGradient: step_size must be positive");
  if (o.momentum < 0.0 || o.momentum >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NesterovAcceleratedGradient: momentum must be in [0, 1)");
  if (o.tolerance < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NesterovAcceleratedGradient: tolerance must be non-negative");
  previous = (double*)datamunge_alloc((4 * n + 1) * sizeof(double));
  if (!previous) return datamunge_error(DATAMUNGE_NO_MEMORY, "NesterovAcceleratedGradient: out of memory");
  look_ahead = previous + n;
  gradient = look_ahead + n;
  next = gradient + n;
  if (n) memcpy(previous, coordinates, n * sizeof(double));
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  for (iteration = 0; iteration < o.max_iterations; ++iteration) {
    double norm_sq = 0.0, next_value = 0.0;
    for (j = 0; j < n; ++j) look_ahead[j] = coordinates[j] + o.momentum * (coordinates[j] - previous[j]);
    if ((st = gradient_into(function->gradient, function->self, look_ahead, n, gradient)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < n; ++j) {
      next[j] = look_ahead[j] - o.step_size * gradient[j];
      norm_sq += gradient[j] * gradient[j];
    }
    if ((st = function->evaluate(function->self, next, n, &next_value)) != DATAMUNGE_OK) goto done;
    if (n) {
      memcpy(previous, coordinates, n * sizeof(double));
      memcpy(coordinates, next, n * sizeof(double));
    }
    result = next_value;
    if (sqrt(norm_sq) <= o.tolerance) break;
  }
  *value = result;
done:
  datamunge_free(previous);
  return st;
}
