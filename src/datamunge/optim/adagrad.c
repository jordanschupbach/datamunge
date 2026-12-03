/** @file adagrad.c
 *  @brief AdaGrad iterations (adagrad.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/adagrad.h>
#include <math.h>

datamunge_optim_AdaGradOptions datamunge_optim_AdaGradOptions_default(void) {
  datamunge_optim_AdaGradOptions o = {0.01, 1e-8, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_AdaGrad_optimize(
    const datamunge_optim_AdaGradOptions*         options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value) {
  datamunge_status status              = DATAMUNGE_OK;
  double*          accumulated_squares = NULL;
  double           current             = 0.0;
  size_t           iteration, j;
  if (options->step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaGrad: step_size must be positive");
  if (options->epsilon <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaGrad: epsilon must be positive");
  if (options->tolerance < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaGrad: tolerance must be non-negative");
  accumulated_squares = (double*)datamunge_calloc(n, sizeof(double));
  if (!accumulated_squares)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "AdaGrad: out of memory");
  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  for (iteration = 0; iteration < options->max_iterations; ++iteration) {
    const double* gradient         = NULL;
    double        gradient_norm_sq = 0.0;
    status                         = datamunge_optim_call_vector(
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
      accumulated_squares[j] += gradient[j] * gradient[j];
      coordinates[j] -=
          options->step_size * gradient[j] / sqrt(accumulated_squares[j] + options->epsilon);
      gradient_norm_sq += gradient[j] * gradient[j];
    }
    status = function->evaluate(function->self, coordinates, n, &current);
    if (status != DATAMUNGE_OK)
      goto done;
    if (sqrt(gradient_norm_sq) <= options->tolerance)
      break;
  }
  *value = current;
done:
  datamunge_free(accumulated_squares);
  return status;
}
