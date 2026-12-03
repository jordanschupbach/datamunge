/** @file trust_region_newton.c
 *  @brief Cauchy-point trust-region Newton iteration (trust_region_newton.h). */
#include <datamunge/optim/trust_region_newton.h>

#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_optim_TrustRegionNewtonOptions datamunge_optim_TrustRegionNewtonOptions_default(void) {
  datamunge_optim_TrustRegionNewtonOptions o = {1.0, 1000.0, 200, 1e-8};
  return o;
}

datamunge_status datamunge_optim_TrustRegionNewton_optimize(const datamunge_optim_TrustRegionNewtonOptions* options,
                                                            const datamunge_optim_HessianFunction* function,
                                                            double* coordinates, size_t n, double* value) {
  const datamunge_optim_TrustRegionNewtonOptions o = *options;
  datamunge_status status;
  double r, v, *y = NULL;
  size_t k, i, j;
  if (o.initial_radius <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TrustRegionNewton: initial_radius must be positive");
  if (n > ((size_t)-1) / sizeof(double) - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "TrustRegionNewton: out of memory");
  y = (double*)datamunge_alloc((n + 1) * sizeof(double));
  if (!y) return datamunge_error(DATAMUNGE_NO_MEMORY, "TrustRegionNewton: out of memory");
  r = o.initial_radius;
  if ((status = function->evaluate(function->self, coordinates, n, &v)) != DATAMUNGE_OK) goto done;
  for (k = 0; k < o.max_iterations; ++k) {
    const double *g = NULL, *h = NULL;
    size_t rows = 0, cols = 0;
    double gg = 0, ghg = 0, a, nv;
    if ((status = datamunge_optim_call_vector(function->gradient, function->self, coordinates, n,
                                              "TrustRegionNewton: gradient", &g, NULL)) != DATAMUNGE_OK)
      goto done;
    if ((status = function->hessian(function->self, coordinates, n, &h, &rows, &cols)) != DATAMUNGE_OK) goto done;
    if (rows < n || cols < n) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TrustRegionNewton: hessian returned %zu x %zu for %zu coordinates",
                               rows, cols, n);
      goto done;
    }
    for (i = 0; i < n; ++i) {
      gg += g[i] * g[i];
      for (j = 0; j < n; ++j) ghg += g[i] * h[i * cols + j] * g[j];
    }
    if (sqrt(gg) <= o.tolerance) break;
    if (ghg > 0) {
      const double cauchy = gg / ghg, clip = r / sqrt(gg);
      a = clip < cauchy ? clip : cauchy; /* std::min(cauchy, clip) */
    } else {
      a = r / sqrt(gg);
    }
    for (i = 0; i < n; ++i) y[i] = coordinates[i] - a * g[i];
    if ((status = function->evaluate(function->self, y, n, &nv)) != DATAMUNGE_OK) goto done;
    if (nv < v) {
      memcpy(coordinates, y, n * sizeof(double));
      v = nv;
      r = 2 * r < o.max_radius ? 2 * r : o.max_radius; /* std::min(max_radius, 2r) */
    } else {
      r *= .5;
    }
    if (r <= o.tolerance) break;
  }
  *value = v;
done:
  datamunge_free(y);
  return status;
}
