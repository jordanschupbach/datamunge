/** @file pde_solvers_test.c
 *  @brief The C uniform Poisson solver: exactness for quadratics, diagnostics, callback errors
 *         and validation. */
#include <datamunge/algorithms/pde_solvers.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

static datamunge_status two(void* user, double x, double* out) {
  (void)x;
  ++*(int*)user;
  *out = 2.0;
  return DATAMUNGE_OK;
}
static datamunge_status fail_second(void* user, double x, double* out) {
  *out = x;
  return ++*(int*)user == 2 ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "source failed") : DATAMUNGE_OK;
}
static datamunge_status nan_source(void* user, double x, double* out) {
  (void)user;
  (void)x;
  *out = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  /* -u'' = 2, u(0) = 0, u(1) = 1 has the solution u = x(2 - x), reproduced exactly up to rounding. */
  int calls = 0;
  datamunge_algorithms_PoissonResult r;
  CHECK_OK(datamunge_algorithms_finite_difference_poisson(two, &calls, 0.0, 1.0, 9, true, &r));
  CHECK(calls == 9 && r.n == 9);
  CHECK(r.u[0] == 0.0 && r.u[10] == 1.0);
  for (size_t i = 1; i <= 9; ++i) CHECK_NEAR(r.u[i], r.x[i] * (2 - r.x[i]), 1e-12);
  CHECK(r.h == 0.1 && r.x[0] == 0 && r.x[10] == 1);
  CHECK_NEAR(r.diagonal, 200, 1e-9);
  CHECK(r.off_diagonal == -r.diagonal / 2);
  CHECK(r.source[0] == 2 && r.rhs[0] == 2 && r.rhs[8] == 2 + 1.0 / (r.h * r.h));
  CHECK(r.max_abs_residual < 1e-9);
  datamunge_algorithms_PoissonResult_free(&r);
  CHECK(r.u == NULL);

  /* n = 1 puts both boundary terms in one entry; plain solves skip diagnostics. */
  calls = 0;
  CHECK_OK(datamunge_algorithms_finite_difference_poisson(two, &calls, 1.0, 3.0, 1, false, &r));
  CHECK(r.x == NULL && r.residual == NULL);
  CHECK_NEAR(r.u[1], 0.25 + 2.0, 1e-15);
  datamunge_algorithms_PoissonResult_free(&r);

  calls = 0;
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(fail_second, &calls, 0, 0, 5, true, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "source failed");
  CHECK(calls == 2 && r.u == NULL);
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(nan_source, NULL, 0, 0, 5, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Poisson source sample is nonfinite");
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(NULL, NULL, 0, 0, 5, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Poisson requires positive n, a source and finite boundaries");
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(two, &calls, 0, 0, 0, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(two, &calls, INFINITY, 0, 3, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(two, &calls, 0, 0, INT_MAX, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Poisson signed grid count overflow");
  CHECK_STATUS(datamunge_algorithms_finite_difference_poisson(two, &calls, 1e308, 0, 3, false, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Poisson arithmetic is nonfinite");
  datamunge_algorithms_PoissonResult_free(NULL);
  return check_finish();
}
