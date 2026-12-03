/** @file amsgrad.c
 *  @brief AMSGrad iterations (amsgrad.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/amsgrad.h>
#include <math.h>

datamunge_optim_AMSGradOptions datamunge_optim_AMSGradOptions_default(void) {
  datamunge_optim_AMSGradOptions o = {0.001, 0.9, 0.999, 1e-8, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_AMSGrad_optimize(
    const datamunge_optim_AMSGradOptions*         options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value) {
  datamunge_status status       = DATAMUNGE_OK;
  double *         first_moment = NULL, *second_moment = NULL, *max_second_moment = NULL;
  double           current = 0.0;
  size_t           iteration, j;
  if (options->step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AMSGrad: step_size must be positive");
  if (options->beta1 < 0.0 || options->beta1 >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AMSGrad: beta1 must be in [0, 1)");
  if (options->beta2 < 0.0 || options->beta2 >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AMSGrad: beta2 must be in [0, 1)");
  if (options->epsilon <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AMSGrad: epsilon must be positive");
  if (options->tolerance < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AMSGrad: tolerance must be non-negative");
  first_moment      = (double*)datamunge_calloc(n, sizeof(double));
  second_moment     = (double*)datamunge_calloc(n, sizeof(double));
  max_second_moment = (double*)datamunge_calloc(n, sizeof(double));
  if (!first_moment || !second_moment || !max_second_moment) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "AMSGrad: out of memory");
    goto done;
  }
  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  for (iteration = 1; iteration <= options->max_iterations; ++iteration) {
    const double* gradient         = NULL;
    double        gradient_norm_sq = 0.0;
    const double  correction1      = 1.0 - pow(options->beta1, (double)iteration);
    const double  correction2      = 1.0 - pow(options->beta2, (double)iteration);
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
      double corrected_first, corrected_max_second;
      first_moment[j] = options->beta1 * first_moment[j] + (1.0 - options->beta1) * gradient[j];
      second_moment[j] =
          options->beta2 * second_moment[j] + (1.0 - options->beta2) * gradient[j] * gradient[j];
      /* std::max(max_second_moment[j], second_moment[j]) */
      max_second_moment[j] =
          max_second_moment[j] < second_moment[j] ? second_moment[j] : max_second_moment[j];
      corrected_first      = first_moment[j] / correction1;
      corrected_max_second = max_second_moment[j] / correction2;
      coordinates[j] -=
          options->step_size * corrected_first / (sqrt(corrected_max_second) + options->epsilon);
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
  datamunge_free(first_moment);
  datamunge_free(second_moment);
  datamunge_free(max_second_moment);
  return status;
}
