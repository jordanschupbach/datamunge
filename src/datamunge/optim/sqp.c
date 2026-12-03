/** @file sqp.c
 *  @brief Gradient step plus per-row constraint projection (C port of the former sqp.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/sqp.h>

#include <math.h>
#include <string.h>

datamunge_optim_SQPOptions datamunge_optim_SQPOptions_default(void) {
  datamunge_optim_SQPOptions o;
  o.step_size = 1.0;
  o.regularization = 1e-6;
  o.max_iterations = 200;
  o.tolerance = 1e-8;
  return o;
}

/** @brief Copies the first @p n entries of the gradient at @p x (at least @p n required). */
static datamunge_status gradient_into(datamunge_optim_VectorFn fn, void* self, const double* x, size_t n, double* out) {
  const double* g = NULL;
  DATAMUNGE_TRY(datamunge_optim_call_vector(fn, self, x, n, "EqualityConstrainedFunction::gradient", &g, NULL));
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SQP_optimize(const datamunge_optim_SQPOptions* options,
                                              const datamunge_optim_EqualityConstrainedFunction* function, double* x,
                                              size_t n, double* value) {
  const datamunge_optim_SQPOptions o = *options;
  double* g;
  size_t it, p, k;
  datamunge_status st = DATAMUNGE_OK;
  g = (double*)datamunge_alloc((n + 1) * sizeof(double));
  if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "SQP: out of memory");
  for (it = 0; it < o.max_iterations; ++it) {
    const double *c = NULL, *jac = NULL;
    size_t m = 0, rows = 0, cols = 0;
    double cn = 0;
    if ((st = gradient_into(function->gradient, function->self, x, n, g)) != DATAMUNGE_OK) goto done;
    for (p = 0; p < n; ++p) x[p] -= o.step_size * g[p];
    if ((st = function->constraints(function->self, x, n, &c, &m)) != DATAMUNGE_OK) goto done;
    if ((st = function->constraint_jacobian(function->self, x, n, &jac, &rows, &cols)) != DATAMUNGE_OK) goto done;
    if (m > 0 && (rows < m || cols < n)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SQP: constraint Jacobian has wrong dimension");
      goto done;
    }
    for (k = 0; k < m; ++k) {
      const double* row = jac + k * cols;
      double nn = 0;
      for (p = 0; p < cols; ++p) nn += row[p] * row[p]; /* the whole row, as the C++ loop */
      for (p = 0; p < n; ++p) x[p] -= row[p] * c[k] / (nn + o.regularization);
      cn += c[k] * c[k];
    }
    if (sqrt(cn) <= o.tolerance && sqrt(o.step_size * o.step_size) <= o.tolerance) break;
  }
  st = function->evaluate(function->self, x, n, value);
done:
  datamunge_free(g);
  return st;
}
