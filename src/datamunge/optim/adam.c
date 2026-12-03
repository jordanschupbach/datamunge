/** @file adam.c
 *  @brief Adam iterations (adam.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/adam.h>
#include <math.h>

datamunge_optim_AdamOptions datamunge_optim_AdamOptions_default(void) {
  datamunge_optim_AdamOptions o = {0.001, 0.9, 0.999, 1e-8, 10000, 1e-8};
  return o;
}

datamunge_status datamunge_optim_Adam_optimize(
    const datamunge_optim_AdamOptions*            options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value) {
  datamunge_status status  = DATAMUNGE_OK;
  double*          m       = (double*)datamunge_calloc(n, sizeof(double));
  double*          v       = (double*)datamunge_calloc(n, sizeof(double));
  double           current = 0.0;
  size_t           iter, j;
  if (!m || !v) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Adam: out of memory");
    goto done;
  }
  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  for (iter = 1; iter <= options->max_iterations; ++iter) {
    const double* grad         = NULL;
    double        grad_norm_sq = 0.0, new_value = 0.0;
    const double  bias_correction1 = 1.0 - pow(options->beta1, (double)iter);
    const double  bias_correction2 = 1.0 - pow(options->beta2, (double)iter);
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
      double m_hat, v_hat;
      m[j]  = options->beta1 * m[j] + (1.0 - options->beta1) * grad[j];
      v[j]  = options->beta2 * v[j] + (1.0 - options->beta2) * grad[j] * grad[j];
      m_hat = m[j] / bias_correction1;
      v_hat = v[j] / bias_correction2;
      coordinates[j] -= options->step_size * m_hat / (sqrt(v_hat) + options->epsilon);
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
  datamunge_free(m);
  datamunge_free(v);
  return status;
}
