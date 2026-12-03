/** @file proximal_gradient.c
 *  @brief Proximal gradient iteration (C port of the former proximal_gradient.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/proximal_gradient.h>

#include <math.h>
#include <string.h>

datamunge_optim_ProximalGradientOptions datamunge_optim_ProximalGradientOptions_default(void) {
  datamunge_optim_ProximalGradientOptions o;
  o.step_size = 0.01;
  o.max_iterations = 10000;
  o.tolerance = 1e-8;
  return o;
}

/** @brief Copies the first @p n entries of the gradient at @p x (at least @p n required). */
static datamunge_status gradient_into(datamunge_optim_VectorFn fn, void* self, const double* x, size_t n, double* out) {
  const double* g = NULL;
  DATAMUNGE_TRY(datamunge_optim_call_vector(fn, self, x, n, "ProximalFunction::gradient", &g, NULL));
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_ProximalGradient_optimize(const datamunge_optim_ProximalGradientOptions* options,
                                                            const datamunge_optim_ProximalFunction* function,
                                                            double* coordinates, size_t n, double* value) {
  const datamunge_optim_ProximalGradientOptions o = *options;
  double *gradient, *trial, *next;
  datamunge_status st = DATAMUNGE_OK;
  size_t i, j;
  if (o.step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ProximalGradient: step_size must be positive");
  if (n > (size_t)-1 / sizeof(double) / 3 - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "ProximalGradient: out of memory");
  gradient = (double*)datamunge_alloc((3 * n + 1) * sizeof(double));
  if (!gradient) return datamunge_error(DATAMUNGE_NO_MEMORY, "ProximalGradient: out of memory");
  trial = gradient + n;
  next = trial + n;
  for (i = 0; i < o.max_iterations; ++i) {
    double change = 0;
    if ((st = gradient_into(function->gradient, function->self, coordinates, n, gradient)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < n; ++j) trial[j] = coordinates[j] - o.step_size * gradient[j];
    {
      const double* out = NULL;
      size_t size = 0;
      if ((st = function->proximal(function->self, trial, n, o.step_size, &out, &size)) != DATAMUNGE_OK) goto done;
      if (size != n) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ProximalGradient: proximal returned wrong dimension");
        goto done;
      }
      if (n) memcpy(next, out, n * sizeof(double));
    }
    for (j = 0; j < n; ++j) {
      const double d = next[j] - coordinates[j];
      change += d * d;
    }
    if (n) memcpy(coordinates, next, n * sizeof(double));
    if (sqrt(change) <= o.tolerance) break;
  }
  st = function->evaluate(function->self, coordinates, n, value);
done:
  datamunge_free(gradient);
  return st;
}
