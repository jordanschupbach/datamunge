/** @file rmsprop.c
 *  @brief RMSProp update loop (C port of the former rmsprop.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/rmsprop.h>

#include <math.h>
#include <string.h>

datamunge_optim_RMSPropOptions datamunge_optim_RMSPropOptions_default(void) {
  datamunge_optim_RMSPropOptions o;
  o.step_size = 0.001;
  o.decay_rate = 0.9;
  o.epsilon = 1e-8;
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

datamunge_status datamunge_optim_RMSProp_optimize(const datamunge_optim_RMSPropOptions* options,
                                                  const datamunge_optim_DifferentiableFunction* function, double* coordinates,
                                                  size_t n, double* value) {
  const datamunge_optim_RMSPropOptions o = *options;
  double *mean_squares, *gradient;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t iteration, j;
  if (o.step_size <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RMSProp: step_size must be positive");
  if (o.decay_rate < 0.0 || o.decay_rate >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RMSProp: decay_rate must be in [0, 1)");
  if (o.epsilon <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RMSProp: epsilon must be positive");
  if (o.tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RMSProp: tolerance must be non-negative");
  mean_squares = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!mean_squares) return datamunge_error(DATAMUNGE_NO_MEMORY, "RMSProp: out of memory");
  gradient = mean_squares + n;
  for (j = 0; j < n; ++j) mean_squares[j] = 0.0;
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  for (iteration = 0; iteration < o.max_iterations; ++iteration) {
    double gradient_norm_sq = 0.0;
    if ((st = gradient_into(function->gradient, function->self, coordinates, n, gradient)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < n; ++j) {
      mean_squares[j] = o.decay_rate * mean_squares[j] + (1.0 - o.decay_rate) * gradient[j] * gradient[j];
      coordinates[j] -= o.step_size * gradient[j] / (sqrt(mean_squares[j]) + o.epsilon);
      gradient_norm_sq += gradient[j] * gradient[j];
    }
    if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
    if (sqrt(gradient_norm_sq) <= o.tolerance) break;
  }
  *value = result;
done:
  datamunge_free(mean_squares);
  return st;
}
