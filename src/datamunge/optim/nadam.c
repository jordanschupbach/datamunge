/** @file nadam.c
 *  @brief Nadam update loop (C port of the former nadam.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/nadam.h>

#include <math.h>
#include <string.h>

datamunge_optim_NadamOptions datamunge_optim_NadamOptions_default(void) {
  datamunge_optim_NadamOptions o;
  o.step_size = 0.001;
  o.beta1 = 0.9;
  o.beta2 = 0.999;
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

datamunge_status datamunge_optim_Nadam_optimize(const datamunge_optim_NadamOptions* options,
                                                const datamunge_optim_DifferentiableFunction* function, double* coordinates,
                                                size_t n, double* value) {
  const datamunge_optim_NadamOptions o = *options;
  double *first = NULL, *second = NULL, *gradient = NULL;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t iteration, j;
  if (o.step_size <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nadam: step_size must be positive");
  if (o.beta1 < 0.0 || o.beta1 >= 1.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nadam: beta1 must be in [0, 1)");
  if (o.beta2 < 0.0 || o.beta2 >= 1.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nadam: beta2 must be in [0, 1)");
  if (o.epsilon <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nadam: epsilon must be positive");
  if (o.tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Nadam: tolerance must be non-negative");
  first = (double*)datamunge_alloc((3 * n + 1) * sizeof(double));
  if (!first) return datamunge_error(DATAMUNGE_NO_MEMORY, "Nadam: out of memory");
  second = first + n;
  gradient = second + n;
  for (j = 0; j < 2 * n; ++j) first[j] = 0.0;
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  for (iteration = 1; iteration <= o.max_iterations; ++iteration) {
    double first_correction, second_correction, norm_sq = 0.0;
    if ((st = gradient_into(function->gradient, function->self, coordinates, n, gradient)) != DATAMUNGE_OK) goto done;
    first_correction = 1.0 - pow(o.beta1, (double)iteration);
    second_correction = 1.0 - pow(o.beta2, (double)iteration);
    for (j = 0; j < n; ++j) {
      double nesterov_first;
      first[j] = o.beta1 * first[j] + (1.0 - o.beta1) * gradient[j];
      second[j] = o.beta2 * second[j] + (1.0 - o.beta2) * gradient[j] * gradient[j];
      nesterov_first = o.beta1 * first[j] / first_correction + (1.0 - o.beta1) * gradient[j] / first_correction;
      coordinates[j] -= o.step_size * nesterov_first / (sqrt(second[j] / second_correction) + o.epsilon);
      norm_sq += gradient[j] * gradient[j];
    }
    if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
    if (sqrt(norm_sq) <= o.tolerance) break;
  }
  *value = result;
done:
  datamunge_free(first);
  return st;
}
