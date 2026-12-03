/** @file newton.c
 *  @brief Damped Newton iteration (C port of the former newton.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/newton.h>

#include <math.h>
#include <string.h>

datamunge_optim_NewtonOptions datamunge_optim_NewtonOptions_default(void) {
  datamunge_optim_NewtonOptions o;
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  o.damping = 1e-10;
  return o;
}

datamunge_status datamunge_optim_Newton_optimize(const datamunge_optim_NewtonOptions* options,
                                                 const datamunge_optim_HessianFunction* function, double* x, size_t n,
                                                 double* value) {
  const datamunge_optim_NewtonOptions o = *options;
  double *g = NULL, *hessian = NULL, **h = NULL;
  datamunge_status st = DATAMUNGE_OK;
  size_t k, i;
  if (n && n > (size_t)-1 / sizeof(double) / n - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "Newton: out of memory");
  g = (double*)datamunge_alloc((n + 1) * sizeof(double));
  hessian = (double*)datamunge_alloc((n * n + 1) * sizeof(double));
  h = (double**)datamunge_alloc((n + 1) * sizeof(double*));
  if (!g || !hessian || !h) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Newton: out of memory");
    goto done;
  }
  for (k = 0; k < o.max_iterations; ++k) {
    double norm = 0;
    size_t c, r, j, size = 0, rows = 0, cols = 0;
    const double *gv = NULL, *hv = NULL;
    if ((st = datamunge_optim_call_vector(function->gradient, function->self, x, n, "HessianFunction::gradient", &gv,
                                          &size)) != DATAMUNGE_OK)
      goto done;
    for (i = 0; i < size; ++i) norm += gv[i] * gv[i]; /* every returned entry, as the C++ loop */
    if (n) memcpy(g, gv, n * sizeof(double));
    if (sqrt(norm) <= o.tolerance) break;
    if ((st = function->hessian(function->self, x, n, &hv, &rows, &cols)) != DATAMUNGE_OK) goto done;
    if (rows < n || cols != n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newton: Hessian has wrong dimension");
      goto done;
    }
    if (n) memcpy(hessian, hv, n * n * sizeof(double));
    for (i = 0; i < n; ++i) {
      h[i] = hessian + i * n;
      h[i][i] += o.damping;
    }
    for (c = 0; c < n; ++c) {
      size_t p = c;
      double* row;
      double t;
      for (r = c + 1; r < n; ++r)
        if (fabs(h[r][c]) > fabs(h[p][c])) p = r;
      if (fabs(h[p][c]) < 1e-15) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newton: singular Hessian");
        goto done;
      }
      row = h[p];
      h[p] = h[c];
      h[c] = row;
      t = g[p];
      g[p] = g[c];
      g[c] = t;
      for (r = c + 1; r < n; ++r) {
        const double q = h[r][c] / h[c][c];
        for (j = c; j < n; ++j) h[r][j] -= q * h[c][j];
        g[r] -= q * g[c];
      }
    }
    for (i = n; i-- > 0;) {
      for (j = i + 1; j < n; ++j) g[i] -= h[i][j] * g[j];
      g[i] /= h[i][i];
      x[i] -= g[i];
    }
  }
  st = function->evaluate(function->self, x, n, value);
done:
  datamunge_free(g);
  datamunge_free(hessian);
  datamunge_free(h);
  return st;
}
