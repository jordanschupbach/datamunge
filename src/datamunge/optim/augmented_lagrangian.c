/** @file augmented_lagrangian.c
 *  @brief Augmented Lagrangian iterations (augmented_lagrangian.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/augmented_lagrangian.h>
#include <math.h>
#include <string.h>

datamunge_optim_AugmentedLagrangianOptions datamunge_optim_AugmentedLagrangianOptions_default(
    void) {
  datamunge_optim_AugmentedLagrangianOptions o = {0.01, 1.0, 50, 200, 1e-8};
  return o;
}

/** @brief Constraint values at @p x; fails when there are more than @p limit of them. */
static datamunge_status constraints_at(
    const datamunge_optim_EqualityConstrainedFunction* f,
    const double*                                      x,
    size_t                                             n,
    size_t                                             limit,
    const double**                                     c,
    size_t*                                            m) {
  DATAMUNGE_TRY(f->constraints(f->self, x, n, c, m));
  if (*m > limit)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "AugmentedLagrangian: constraints returned %zu values after %zu at the start",
        *m,
        limit);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_AugmentedLagrangian_optimize(
    const datamunge_optim_AugmentedLagrangianOptions*  options,
    const datamunge_optim_EqualityConstrainedFunction* function,
    double*                                            coordinates,
    size_t                                             n,
    double*                                            value) {
  datamunge_status status = DATAMUNGE_OK;
  const double*    c      = NULL;
  size_t           m = 0, size = 0, outer, inner, k, p, capacity = 0;
  double *         lambda = NULL, *g = NULL;
  double           rho;
  if (options->step_size <= 0 || options->initial_penalty <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "AugmentedLagrangian: positive step_size and penalty required");
  DATAMUNGE_TRY(function->constraints(function->self, coordinates, n, &c, &m));
  lambda = (double*)datamunge_calloc(m, sizeof(double));
  if (!lambda)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "AugmentedLagrangian: out of memory");
  rho = options->initial_penalty;
  for (outer = 0; outer < options->max_outer_iterations; ++outer) {
    double norm = 0;
    for (inner = 0; inner < options->inner_iterations; ++inner) {
      const double *gradient = NULL, *jacobian = NULL;
      size_t        gsize = 0, count = 0, rows = 0, cols = 0;
      double        scale, t;
      status = datamunge_optim_call_vector(
          function->gradient,
          function->self,
          coordinates,
          n,
          "DifferentiableFunction::gradient",
          &gradient,
          &gsize);
      if (status != DATAMUNGE_OK)
        goto done;
      if (gsize > capacity || !g) {
        double* grown = (double*)datamunge_realloc(g, gsize * sizeof(double));
        if (!grown) {
          status = datamunge_error(DATAMUNGE_NO_MEMORY, "AugmentedLagrangian: out of memory");
          goto done;
        }
        g        = grown;
        capacity = gsize;
      }
      if (gsize)
        memcpy(g, gradient, gsize * sizeof(double));
      status = constraints_at(function, coordinates, n, m, &c, &count);
      if (status != DATAMUNGE_OK)
        goto done;
      status =
          function->constraint_jacobian(function->self, coordinates, n, &jacobian, &rows, &cols);
      if (status != DATAMUNGE_OK)
        goto done;
      if (rows < count || (count && cols < n)) {
        status = datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT,
            "AugmentedLagrangian: constraint_jacobian returned %zu x %zu for %zu constraints",
            rows,
            cols,
            count);
        goto done;
      }
      for (k = 0; k < count; ++k)
        for (p = 0; p < n; ++p)
          g[p] += (lambda[k] + rho * c[k]) * jacobian[k * cols + p];
      norm = 0;
      for (p = 0; p < gsize; ++p)
        norm += g[p] * g[p];
      t     = 1.0 / (options->step_size * sqrt(norm) + 1e-12);
      scale = t < 1.0 ? t : 1.0; /* std::min(1.0, t) */
      for (p = 0; p < n; ++p)
        coordinates[p] -= scale * options->step_size * g[p];
    }
    status = constraints_at(function, coordinates, n, m, &c, &size);
    if (status != DATAMUNGE_OK)
      goto done;
    norm = 0;
    for (k = 0; k < size; ++k) {
      lambda[k] += rho * c[k];
      norm += c[k] * c[k];
    }
    if (sqrt(norm) <= options->tolerance)
      break;
    rho *= 2;
  }
  status = function->evaluate(function->self, coordinates, n, value);
done:
  datamunge_free(lambda);
  datamunge_free(g);
  return status;
}
