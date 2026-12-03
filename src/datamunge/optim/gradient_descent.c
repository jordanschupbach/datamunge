/** @file gradient_descent.c
 *  @brief Momentum gradient descent iterations (gradient_descent.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/gradient_descent.h>
#include <math.h>

datamunge_optim_GradientDescentOptions datamunge_optim_GradientDescentOptions_default(void) {
  datamunge_optim_GradientDescentOptions o = {0.01, 0.0, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_GradientDescent_optimize(
    const datamunge_optim_GradientDescentOptions* options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value) {
  datamunge_status status   = DATAMUNGE_OK;
  double*          velocity = (double*)datamunge_calloc(n, sizeof(double));
  double           current  = 0.0;
  size_t           iter, j;
  if (!velocity)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GradientDescent: out of memory");
  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  for (iter = 0; iter < options->max_iterations; ++iter) {
    const double* grad         = NULL;
    double        grad_norm_sq = 0.0, new_value = 0.0;
    int           converged;
    status = datamunge_optim_call_vector(
        function->gradient,
        function->self,
        coordinates,
        n,
        "DifferentiableFunction::gradient",
        &grad,
        NULL);
    if (status != DATAMUNGE_OK)
      goto done;
    for (j = 0; j < n; ++j) {
      velocity[j] = options->momentum * velocity[j] - options->step_size * grad[j];
      coordinates[j] += velocity[j];
      grad_norm_sq += grad[j] * grad[j];
    }
    status = function->evaluate(function->self, coordinates, n, &new_value);
    if (status != DATAMUNGE_OK)
      goto done;
    converged =
        sqrt(grad_norm_sq) < options->tolerance || fabs(new_value - current) < options->tolerance;
    current = new_value;
    if (converged)
      break;
  }
  *value = current;
done:
  datamunge_free(velocity);
  return status;
}
