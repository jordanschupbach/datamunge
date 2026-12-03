/** @file interior_point.c
 *  @brief Log-barrier descent with feasibility-preserving step halving (C port of the former
 *         interior_point.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/interior_point.h>

#include <string.h>

datamunge_optim_InteriorPointOptions datamunge_optim_InteriorPointOptions_default(void) {
  datamunge_optim_InteriorPointOptions o;
  o.step_size = 0.01;
  o.initial_barrier = 1.0;
  o.barrier_decay = 0.1;
  o.max_outer_iterations = 20;
  o.inner_iterations = 200;
  return o;
}

/** @brief Copies the first @p n entries of the gradient at @p x (at least @p n required). */
static datamunge_status gradient_into(datamunge_optim_VectorFn fn, void* self, const double* x, size_t n, double* out) {
  const double* g = NULL;
  DATAMUNGE_TRY(datamunge_optim_call_vector(fn, self, x, n, "InequalityConstrainedFunction::gradient", &g, NULL));
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_InteriorPoint_optimize(const datamunge_optim_InteriorPointOptions* options,
                                                       const datamunge_optim_InequalityConstrainedFunction* function,
                                                       double* x, size_t n, double* value) {
  const datamunge_optim_InteriorPointOptions o = *options;
  double *g, *y;
  size_t outer, it, k, p;
  double mu = o.initial_barrier;
  datamunge_status st = DATAMUNGE_OK;
  if (n > (size_t)-1 / sizeof(double) / 2 - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "InteriorPoint: out of memory");
  g = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "InteriorPoint: out of memory");
  y = g + n;
  for (outer = 0; outer < o.max_outer_iterations; ++outer) {
    for (it = 0; it < o.inner_iterations; ++it) {
      const double *c = NULL, *jac = NULL;
      size_t m = 0, rows = 0, cols = 0;
      double step;
      if ((st = function->inequalities(function->self, x, n, &c, &m)) != DATAMUNGE_OK) goto done;
      if ((st = function->inequality_jacobian(function->self, x, n, &jac, &rows, &cols)) != DATAMUNGE_OK) goto done;
      if ((st = gradient_into(function->gradient, function->self, x, n, g)) != DATAMUNGE_OK) goto done;
      for (k = 0; k < m; ++k) {
        if (c[k] >= 0) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InteriorPoint: starting point must be strictly feasible");
          goto done;
        }
        if (rows <= k || cols < n) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InteriorPoint: inequality Jacobian has wrong dimension");
          goto done;
        }
        for (p = 0; p < n; ++p) g[p] -= mu * jac[k * cols + p] / c[k];
      }
      /* c is not used past this point: the trial calls below may replace its storage. */
      step = o.step_size;
      for (;;) {
        const double* trial = NULL;
        size_t count = 0;
        int feasible = 1;
        for (p = 0; p < n; ++p) y[p] = x[p] - step * g[p];
        if ((st = function->inequalities(function->self, y, n, &trial, &count)) != DATAMUNGE_OK) goto done;
        for (k = 0; k < count; ++k)
          if (trial[k] >= 0) feasible = 0;
        if (feasible) {
          if (n) memcpy(x, y, n * sizeof(double));
          break;
        }
        step *= .5;
        if (step < 1e-15) {
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "InteriorPoint: unable to find feasible step");
          goto done;
        }
      }
    }
    mu *= o.barrier_decay;
  }
  st = function->evaluate(function->self, x, n, value);
done:
  datamunge_free(g);
  return st;
}
