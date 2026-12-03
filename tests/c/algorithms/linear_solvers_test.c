/** @file linear_solvers_test.c
 *  @brief C tests for linear_solvers.h. */
#include "../check.h"
#include <datamunge/algorithms/linear_solvers.h>
#include <math.h>

static const double A[2][2] = {{4, 1}, {2, 3}};

static datamunge_status apply(void* user, const double* x, size_t n, double* y, size_t* y_size) {
  size_t i, j;
  (void)user;
  for (i = 0; i < n; ++i) {
    y[i] = 0;
    for (j = 0; j < n; ++j) y[i] += A[i][j] * x[j];
  }
  *y_size = n;
  return DATAMUNGE_OK;
}

static datamunge_status apply_t(void* user, const double* x, size_t n, double* y, size_t* y_size) {
  size_t i, j;
  (void)user;
  for (j = 0; j < n; ++j) {
    y[j] = 0;
    for (i = 0; i < n; ++i) y[j] += A[i][j] * x[i];
  }
  *y_size = n;
  return DATAMUNGE_OK;
}

static datamunge_status short_op(void* user, const double* x, size_t n, double* y, size_t* y_size) {
  (void)user;
  (void)x;
  (void)y;
  *y_size = n - 1;
  return DATAMUNGE_OK;
}

int main(void) {
  /* 4x + y = 1, 2x + 3y = 2  ->  x = 0.1, y = 0.6 */
  const double* rows[2] = {A[0], A[1]};
  const size_t widths[2] = {2, 2}, short_widths[2] = {2, 1};
  const double b[2] = {1, 2}, zero[2] = {0, 0}, bad_shadow[3] = {1, 1, 1};
  datamunge_algorithms_IterativeSolution s;
  datamunge_algorithms_BiCGResult r;
  CHECK_OK(datamunge_algorithms_biconjugate_gradient(rows, widths, 2, b, 2, 100, 1e-12, &s));
  CHECK(s.converged && s.x_size == 2 && fabs(s.x[0] - 0.1) < 1e-10 && fabs(s.x[1] - 0.6) < 1e-10);
  CHECK(s.iterations <= 2 && s.residual < 1e-12);
  datamunge_algorithms_IterativeSolution_free(&s);
  CHECK_STATUS(datamunge_algorithms_biconjugate_gradient(rows, widths, 2, b, 1, 100, 1e-12, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_biconjugate_gradient(rows, short_widths, 2, b, 2, 100, 1e-12, &s),
               DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algorithms_biconjugate_gradient_operator(apply, apply_t, NULL, b, 2, 100, 1e-12, NULL, 0, &r));
  CHECK(r.converged && !r.breakdown && fabs(r.x[0] - 0.1) < 1e-10 && fabs(r.x[1] - 0.6) < 1e-10);
  CHECK(r.products == 2 * r.iterations && r.residual_count == (size_t)r.iterations + 1);
  CHECK(r.residual_history[0] == 1.0);
  datamunge_algorithms_BiCGResult_free(&r);
  CHECK_OK(datamunge_algorithms_biconjugate_gradient_operator(apply, apply_t, NULL, zero, 2, 100, 1e-12, NULL, 0, &r));
  CHECK(r.converged && r.iterations == 0 && r.residual_count == 1 && r.residual_history[0] == 0.0);
  datamunge_algorithms_BiCGResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_biconjugate_gradient_operator(apply, apply_t, NULL, b, 2, 100, 1e-12, bad_shadow,
                                                                  3, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "biconjugate_gradient: the shadow residual must have the size of b");
  CHECK_STATUS(datamunge_algorithms_biconjugate_gradient_operator(short_op, apply_t, NULL, b, 2, 100, 1e-12, NULL, 0,
                                                                  &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "biconjugate_gradient: the operators must return vectors of the size of b");
  return check_finish();
}
