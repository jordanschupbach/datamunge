/** @file adadelta.c
 *  @brief AdaDelta iterations (adadelta.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/adadelta.h>
#include <math.h>

datamunge_optim_AdaDeltaOptions datamunge_optim_AdaDeltaOptions_default(void) {
  datamunge_optim_AdaDeltaOptions o = {0.95, 1e-6, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_AdaDelta_optimize(
    const datamunge_optim_AdaDeltaOptions*        options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value) {
  datamunge_status status           = DATAMUNGE_OK;
  double *         gradient_squares = NULL, *update_squares = NULL;
  double           current = 0.0;
  size_t           iteration, j;
  if (options->decay_rate < 0.0 || options->decay_rate >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaDelta: decay_rate must be in [0, 1)");
  if (options->epsilon <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaDelta: epsilon must be positive");
  if (options->tolerance < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaDelta: tolerance must be non-negative");
  gradient_squares = (double*)datamunge_calloc(n, sizeof(double));
  update_squares   = (double*)datamunge_calloc(n, sizeof(double));
  if (!gradient_squares || !update_squares) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "AdaDelta: out of memory");
    goto done;
  }
  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  for (iteration = 0; iteration < options->max_iterations; ++iteration) {
    const double* gradient = NULL;
    double        norm_sq  = 0.0;
    status                 = datamunge_optim_call_vector(
        function->gradient,
        function->self,
        coordinates,
        n,
        "DifferentiableFunction::gradient",
        &gradient,
        NULL);
    if (status != DATAMUNGE_OK)
      goto done;
    for (j = 0; j < n; ++j) {
      double update;
      gradient_squares[j] = options->decay_rate * gradient_squares[j] +
                            (1.0 - options->decay_rate) * gradient[j] * gradient[j];
      update = -sqrt(update_squares[j] + options->epsilon) /
               sqrt(gradient_squares[j] + options->epsilon) * gradient[j];
      coordinates[j] += update;
      update_squares[j] =
          options->decay_rate * update_squares[j] + (1.0 - options->decay_rate) * update * update;
      norm_sq += gradient[j] * gradient[j];
    }
    status = function->evaluate(function->self, coordinates, n, &current);
    if (status != DATAMUNGE_OK)
      goto done;
    if (sqrt(norm_sq) <= options->tolerance)
      break;
  }
  *value = current;
done:
  datamunge_free(gradient_squares);
  datamunge_free(update_squares);
  return status;
}
