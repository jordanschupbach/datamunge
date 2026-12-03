/** @file fista.c
 *  @brief FISTA accelerated proximal gradient iterations (fista.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/fista.h>
#include <math.h>
#include <string.h>

datamunge_optim_FISTAOptions datamunge_optim_FISTAOptions_default(void) {
  datamunge_optim_FISTAOptions o = {0.01, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_FISTA_optimize(
    const datamunge_optim_FISTAOptions*     options,
    const datamunge_optim_ProximalFunction* function,
    double*                                 coordinates,
    size_t                                  n,
    double*                                 value) {
  datamunge_status status = DATAMUNGE_OK;
  double *         y = NULL, *z = NULL;
  double           t = 1;
  size_t           i, j;
  if (options->step_size <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FISTA: step_size must be positive");
  y = (double*)datamunge_alloc(n * sizeof(double));
  z = (double*)datamunge_alloc(n * sizeof(double));
  if (!y || !z) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "FISTA: out of memory");
    goto done;
  }
  if (n)
    memcpy(y, coordinates, n * sizeof(double));
  for (i = 0; i < options->max_iterations; ++i) {
    const double *g = NULL, *next = NULL;
    size_t        count = 0;
    double        d     = 0, nt;
    status              = datamunge_optim_call_vector(
        function->gradient, function->self, y, n, "ProximalFunction::gradient", &g, NULL);
    if (status != DATAMUNGE_OK)
      goto done;
    for (j = 0; j < n; ++j)
      z[j] = y[j] - options->step_size * g[j];
    status = function->proximal(function->self, z, n, options->step_size, &next, &count);
    if (status != DATAMUNGE_OK)
      goto done;
    if (count < n) {
      status = datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "ProximalFunction::proximal returned %zu values for %zu coordinates",
          count,
          n);
      goto done;
    }
    for (j = 0; j < n; ++j) {
      const double q = next[j] - coordinates[j];
      d += q * q;
    }
    nt = .5 * (1 + sqrt(1 + 4 * t * t));
    for (j = 0; j < n; ++j)
      y[j] = next[j] + (t - 1) / nt * (next[j] - coordinates[j]);
    if (n)
      memcpy(coordinates, next, n * sizeof(double));
    t = nt;
    if (sqrt(d) <= options->tolerance)
      break;
  }
  status = function->evaluate(function->self, coordinates, n, value);
done:
  datamunge_free(y);
  datamunge_free(z);
  return status;
}
