/** @file coordinate_descent.c
 *  @brief Cyclic coordinate descent with per-coordinate Armijo backtracking
 *         (coordinate_descent.h). */
#include <datamunge/optim/coordinate_descent.h>
#include <math.h>

datamunge_optim_CoordinateDescentOptions datamunge_optim_CoordinateDescentOptions_default(void) {
  datamunge_optim_CoordinateDescentOptions o = {1.0, 1000, 1e-8, 1e-4, 0.5, 30};
  return o;
}

datamunge_status datamunge_optim_CoordinateDescent_optimize(
    const datamunge_optim_CoordinateDescentOptions* options,
    const datamunge_optim_DifferentiableFunction*   function,
    double*                                         coordinates,
    size_t                                          n,
    double*                                         value) {
  double current = 0.0;
  size_t epoch, j, k;
  if (options->step_size <= 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CoordinateDescent: step_size must be positive");
  if (options->tolerance < 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CoordinateDescent: tolerance must be non-negative");
  if (options->armijo_c1 <= 0.0 || options->armijo_c1 >= 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CoordinateDescent: armijo_c1 must be in (0, 1)");
  if (options->backtracking_factor <= 0.0 || options->backtracking_factor >= 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CoordinateDescent: backtracking_factor must be in (0, 1)");
  DATAMUNGE_TRY(function->evaluate(function->self, coordinates, n, &current));
  for (epoch = 0; epoch < options->max_iterations; ++epoch) {
    const double* gradient = NULL;
    size_t        size     = 0;
    double        norm_sq  = 0.0;
    for (j = 0; j < n; ++j) {
      double partial, original, step;
      int    accepted = 0;
      size_t trial;
      DATAMUNGE_TRY(datamunge_optim_call_vector(
          function->gradient,
          function->self,
          coordinates,
          n,
          "DifferentiableFunction::gradient",
          &gradient,
          NULL));
      partial = gradient[j];
      if (fabs(partial) <= options->tolerance)
        continue;
      original = coordinates[j];
      step     = options->step_size;
      for (trial = 0; trial < options->max_line_search_trials; ++trial) {
        double candidate = 0.0;
        coordinates[j]   = original - step * partial;
        DATAMUNGE_TRY(function->evaluate(function->self, coordinates, n, &candidate));
        if (candidate <= current - options->armijo_c1 * step * partial * partial) {
          current  = candidate;
          accepted = 1;
          break;
        }
        step *= options->backtracking_factor;
      }
      if (!accepted)
        coordinates[j] = original;
    }
    DATAMUNGE_TRY(datamunge_optim_call_vector(
        function->gradient,
        function->self,
        coordinates,
        n,
        "DifferentiableFunction::gradient",
        &gradient,
        &size));
    for (k = 0; k < size; ++k)
      norm_sq += gradient[k] * gradient[k];
    if (sqrt(norm_sq) <= options->tolerance)
      break;
  }
  *value = current;
  return DATAMUNGE_OK;
}
