/* C tests for datamunge/linalg/solvers.h on a 1-D Laplacian. */
#include "../check.h"

#include <datamunge/linalg/solvers.h>

/* y = A x for A = tridiag(-1, 2, -1). */
static datamunge_status laplacian(const double* x, double* y, size_t n, void* userdata) {
  (void)userdata;
  for (size_t i = 0; i < n; ++i) y[i] = 2 * x[i] - (i ? x[i - 1] : 0) - (i + 1 < n ? x[i + 1] : 0);
  return DATAMUNGE_OK;
}

static datamunge_status halve(const double* r, double* z, size_t n, void* userdata) {
  (void)userdata;
  for (size_t i = 0; i < n; ++i) z[i] = r[i] / 2;
  return DATAMUNGE_OK;
}

static datamunge_status failing(const double* x, double* y, size_t n, void* userdata) {
  (void)x, (void)y, (void)n, (void)userdata;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "operator failed");
}

static double residual(const double* b, const double* x, size_t n) {
  double y[16], worst = 0;
  laplacian(x, y, n, NULL);
  for (size_t i = 0; i < n; ++i) worst = fabs(y[i] - b[i]) > worst ? fabs(y[i] - b[i]) : worst;
  return worst;
}

int main(void) {
  enum { n = 16 };
  double b[n], x[n];
  for (size_t i = 0; i < n; ++i) b[i] = (double)i - 7.5;
  const datamunge_linalg_SolverOptions opts = {1e-12, 0};
  datamunge_linalg_SolverResult_f64 r;

#define RESET() for (size_t i = 0; i < n; ++i) x[i] = 0
  RESET();
  CHECK_OK(datamunge_linalg_cg_f64(laplacian, NULL, b, n, x, opts, &r));
  CHECK(r.converged && r.iterations <= n);
  CHECK_NEAR(residual(b, x, n), 0, 1e-9);
  RESET();
  CHECK_OK(datamunge_linalg_pcg_f64(laplacian, NULL, halve, NULL, b, n, x, opts, &r));
  CHECK(r.converged);
  CHECK_NEAR(residual(b, x, n), 0, 1e-9);
  RESET();
  CHECK_OK(datamunge_linalg_minres_f64(laplacian, NULL, b, n, x, opts, &r));
  CHECK(r.converged);
  CHECK_NEAR(residual(b, x, n), 0, 1e-9);
  RESET();
  CHECK_OK(datamunge_linalg_gmres_f64(laplacian, NULL, b, n, x, (datamunge_linalg_SolverOptions){1e-12, 400}, 5, &r));
  CHECK_NEAR(residual(b, x, n), 0, 1e-8);
  RESET();
  CHECK_OK(datamunge_linalg_bicgstab_f64(laplacian, NULL, b, n, x, opts, &r));
  CHECK_NEAR(residual(b, x, n), 0, 1e-8);

  /* a failing operator stops the solve with its status */
  RESET();
  CHECK_STATUS(datamunge_linalg_cg_f64(failing, NULL, b, n, x, opts, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "operator failed");

  /* zero right-hand side */
  double zero[n] = {0};
  x[0] = 3;
  CHECK_OK(datamunge_linalg_gmres_f64(laplacian, NULL, zero, n, x, opts, 0, &r));
  CHECK(r.converged && r.iterations == 0 && x[0] == 0);
  return check_finish();
}
