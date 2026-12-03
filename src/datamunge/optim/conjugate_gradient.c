/** @file conjugate_gradient.c
 *  @brief Polak-Ribiere+ nonlinear conjugate gradient with Armijo backtracking
 *         (conjugate_gradient.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/conjugate_gradient.h>
#include <math.h>
#include <string.h>

datamunge_optim_ConjugateGradientOptions datamunge_optim_ConjugateGradientOptions_default(void) {
  datamunge_optim_ConjugateGradientOptions o = {1000, 1e-8, 1e-4, 0.5, 30};
  return o;
}

/** @brief Squared Euclidean norm of @p size values. */
static double squared_norm(const double* vector, size_t size) {
  double result = 0.0;
  size_t i;
  for (i = 0; i < size; ++i)
    result += vector[i] * vector[i];
  return result;
}

/** @brief Gradient at @p x copied into the owned buffer @p *gradient (resized to its length). */
static datamunge_status take_gradient(
    const datamunge_optim_DifferentiableFunction* function,
    const double*                                 x,
    size_t                                        n,
    double**                                      gradient,
    size_t*                                       size,
    size_t                                        min_size) {
  const double* values = NULL;
  size_t        count  = 0;
  DATAMUNGE_TRY(datamunge_optim_call_vector(
      function->gradient,
      function->self,
      x,
      n,
      "DifferentiableFunction::gradient",
      &values,
      &count));
  if (count < min_size)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "DifferentiableFunction::gradient returned %zu values for %zu",
        count,
        min_size);
  if (count != *size || !*gradient) {
    double* grown = (double*)datamunge_realloc(*gradient, count * sizeof(double));
    if (!grown)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ConjugateGradient: out of memory");
    *gradient = grown;
  }
  if (count)
    memcpy(*gradient, values, count * sizeof(double));
  *size = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_ConjugateGradient_optimize(
    const datamunge_optim_ConjugateGradientOptions* options,
    const datamunge_optim_DifferentiableFunction*   function,
    double*                                         coordinates,
    size_t                                          n,
    double*                                         value) {
  datamunge_status status   = DATAMUNGE_OK;
  double *         gradient = NULL, *next_gradient = NULL, *direction = NULL, *candidate = NULL;
  size_t           gradient_size = 0, next_size = 0, direction_size, iteration, j;
  double           current = 0.0;
  if (options->tolerance < 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConjugateGradient: tolerance must be non-negative");
  if (options->armijo_c1 <= 0.0 || options->armijo_c1 >= 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConjugateGradient: armijo_c1 must be in (0, 1)");
  if (options->backtracking_factor <= 0.0 || options->backtracking_factor >= 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConjugateGradient: backtracking_factor must be in (0, 1)");

  status = function->evaluate(function->self, coordinates, n, &current);
  if (status != DATAMUNGE_OK)
    goto done;
  status = take_gradient(function, coordinates, n, &gradient, &gradient_size, 0);
  if (status != DATAMUNGE_OK)
    goto done;
  direction_size = gradient_size;
  direction      = (double*)datamunge_alloc(direction_size * sizeof(double));
  candidate      = (double*)datamunge_alloc(n * sizeof(double));
  if (!direction || !candidate) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "ConjugateGradient: out of memory");
    goto done;
  }
  for (j = 0; j < direction_size; ++j)
    direction[j] = -gradient[j];

  for (iteration = 0; iteration < options->max_iterations; ++iteration) {
    const double gradient_norm_sq = squared_norm(gradient, gradient_size);
    double       slope = 0.0, candidate_value = current, step = 1.0, numerator = 0.0, ratio, beta;
    int          accepted = 0;
    size_t       trial;
    if (sqrt(gradient_norm_sq) <= options->tolerance)
      break;
    for (j = 0; j < direction_size; ++j)
      slope += gradient[j] * direction[j];
    if (slope >= 0.0) {
      for (j = 0; j < direction_size; ++j)
        direction[j] = -gradient[j];
      slope = -gradient_norm_sq;
    }

    for (trial = 0; trial < options->max_line_search_trials; ++trial) {
      for (j = 0; j < n; ++j)
        candidate[j] = coordinates[j] + step * direction[j];
      status = function->evaluate(function->self, candidate, n, &candidate_value);
      if (status != DATAMUNGE_OK)
        goto done;
      if (candidate_value <= current + options->armijo_c1 * step * slope) {
        accepted = 1;
        break;
      }
      step *= options->backtracking_factor;
    }
    if (!accepted)
      break;

    status = take_gradient(
        function,
        candidate,
        n,
        &next_gradient,
        &next_size,
        gradient_size < direction_size ? direction_size : gradient_size);
    if (status != DATAMUNGE_OK)
      goto done;
    for (j = 0; j < gradient_size; ++j)
      numerator += next_gradient[j] * (next_gradient[j] - gradient[j]);
    /* A periodic restart is standard for nonlinear CG (Polak-Ribiere+). */
    ratio = numerator / gradient_norm_sq;
    beta  = 0.0 < ratio ? ratio : 0.0; /* std::max(0.0, ratio) */
    if (direction_size != 0 && (iteration + 1) % direction_size == 0)
      beta = 0.0;
    for (j = 0; j < direction_size; ++j)
      direction[j] = -next_gradient[j] + beta * direction[j];

    if (n)
      memcpy(coordinates, candidate, n * sizeof(double));
    current = candidate_value;
    { /* gradient = next_gradient (the old buffer is reused for the next call) */
      double*      swap      = gradient;
      const size_t swap_size = gradient_size;
      gradient               = next_gradient;
      gradient_size          = next_size;
      next_gradient          = swap;
      next_size              = swap_size;
    }
  }
  *value = current;
done:
  datamunge_free(gradient);
  datamunge_free(next_gradient);
  datamunge_free(direction);
  datamunge_free(candidate);
  return status;
}
