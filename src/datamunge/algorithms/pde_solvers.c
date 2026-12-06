/** @file pde_solvers.c
 *  @brief Checked uniform Poisson assembly over the Thomas solver (see pde_solvers.h). */
#include <datamunge/algorithms/pde_solvers.h>
#include <datamunge/algorithms/thomas.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

static datamunge_status check_finite(double x) {
  return isfinite(x) ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_OVERFLOW, "Poisson arithmetic is nonfinite");
}

static double* alloc_doubles(size_t n) { return (double*)datamunge_alloc(n * sizeof(double)); }

void datamunge_algorithms_PoissonResult_free(datamunge_algorithms_PoissonResult* r) {
  if (!r) return;
  datamunge_free(r->u);
  datamunge_free(r->x);
  datamunge_free(r->source);
  datamunge_free(r->rhs);
  datamunge_free(r->residual);
  memset(r, 0, sizeof *r);
}

static datamunge_status solve(datamunge_algorithms_poisson_source_fn f, void* user, double alpha, double beta, int n,
                              bool diagnostics, datamunge_algorithms_PoissonResult* r, double* a, double* b, double* c,
                              double* d, datamunge_algorithms_ThomasRun* run) {
  const size_t count = (size_t)n;
  const double h = 1.0 / (n + 1), h2 = h * h;
  const double diagonal = 2.0 / h2, off = -1.0 / h2;
  const double left = alpha / h2;
  DATAMUNGE_TRY(check_finite(left));
  const double right = beta / h2;
  DATAMUNGE_TRY(check_finite(right));
  for (size_t i = 0; i < count; ++i) {
    a[i] = off;
    b[i] = diagonal;
    c[i] = off;
  }
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(f(user, (double)(i + 1) * h, &d[i]));
    if (!isfinite(d[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Poisson source sample is nonfinite");
  }
  if (diagnostics) {
    r->h = h;
    r->diagonal = diagonal;
    r->off_diagonal = off;
    memcpy(r->source, d, count * sizeof(double));
  }
  d[0] = d[0] + left;
  DATAMUNGE_TRY(check_finite(d[0]));
  d[count - 1] = d[count - 1] + right;
  DATAMUNGE_TRY(check_finite(d[count - 1]));
  if (diagnostics) memcpy(r->rhs, d, count * sizeof(double));
  DATAMUNGE_TRY(datamunge_algorithms_thomas_run(a, b, c, d, count, NULL, run));
  const double* u = run->x;
  r->u[0] = alpha;
  r->u[count + 1] = beta;
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(check_finite(u[i]));
    r->u[i + 1] = u[i];
  }
  if (diagnostics) {
    r->x[0] = 0;
    r->x[count + 1] = 1;
    for (size_t i = 0; i < count; ++i) r->x[i + 1] = (double)(i + 1) * h;
    for (size_t i = 0; i < count; ++i) {
      long double value = (long double)diagonal * u[i];
      if (i > 0) value += (long double)off * u[i - 1];
      if (i + 1 < count) value += (long double)off * u[i + 1];
      value -= r->rhs[i];
      if (!isfinite(value) || fabsl(value) > DBL_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "Poisson residual does not fit double");
      r->residual[i] = (double)value;
      const double mag = fabs(r->residual[i]);
      if (r->max_abs_residual < mag) r->max_abs_residual = mag;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_finite_difference_poisson(datamunge_algorithms_poisson_source_fn f, void* user,
                                                                double alpha, double beta, int n, bool diagnostics,
                                                                datamunge_algorithms_PoissonResult* out) {
  memset(out, 0, sizeof *out);
  if (n <= 0 || !f || !isfinite(alpha) || !isfinite(beta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Poisson requires positive n, a source and finite boundaries");
  if (n > INT_MAX - 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Poisson signed grid count overflow");
  const size_t count = (size_t)n;
  datamunge_algorithms_PoissonResult r;
  memset(&r, 0, sizeof r);
  r.n = count;
  datamunge_algorithms_ThomasRun run;
  memset(&run, 0, sizeof run);
  double* a = alloc_doubles(count);
  double* b = alloc_doubles(count);
  double* c = alloc_doubles(count);
  double* d = alloc_doubles(count);
  r.u = alloc_doubles(count + 2);
  bool ok = a && b && c && d && r.u;
  if (ok && diagnostics) {
    r.x = alloc_doubles(count + 2);
    r.source = alloc_doubles(count);
    r.rhs = alloc_doubles(count);
    r.residual = alloc_doubles(count);
    ok = r.x && r.source && r.rhs && r.residual;
  }
  datamunge_status st = ok ? solve(f, user, alpha, beta, n, diagnostics, &r, a, b, c, d, &run)
                           : datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  datamunge_algorithms_ThomasRun_free(&run);
  datamunge_free(a);
  datamunge_free(b);
  datamunge_free(c);
  datamunge_free(d);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PoissonResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
