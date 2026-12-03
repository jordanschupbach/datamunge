/** @file gauss_newton_test.c
 *  @brief C tests for Gauss-Newton curve fitting. */
#include <datamunge/algorithms/gauss_newton.h>

#include "../check.h"

/* f(p, x) = p0 + p1 x. */
static datamunge_status line(void* self, const double* p, size_t n, double x, double* out) {
  (void)self;
  (void)n;
  *out = p[0] + p[1] * x;
  return DATAMUNGE_OK;
}
static datamunge_status line_row(void* self, const double* p, size_t n, double x, double* row) {
  (void)self;
  (void)p;
  (void)n;
  row[0] = 1;
  row[1] = x;
  return DATAMUNGE_OK;
}
/* f(p, x) = p0 exp(p1 x), counting calls. */
static datamunge_status expo(void* self, const double* p, size_t n, double x, double* out) {
  (void)n;
  ++*(int*)self;
  *out = p[0] * exp(p[1] * x);
  return DATAMUNGE_OK;
}
static datamunge_status failing(void* self, const double* p, size_t n, double x, double* out) {
  (void)self;
  (void)p;
  (void)n;
  (void)x;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "model failed");
}

int main(void) {
  const double xs[3] = {-1, 0, 1}, ys[3] = {0, 2, 4}, p0[2] = {0, 0};
  datamunge_algorithms_GaussNewtonModel analytic = {NULL, line, line_row};
  datamunge_algorithms_GaussNewtonLinearization lin;
  CHECK_OK(datamunge_algorithms_gauss_newton_linearize(&analytic, xs, ys, 3, p0, 2, &lin));
  CHECK(lin.n == 3 && lin.p == 2 && lin.residuals[2] == -4 && lin.jacobian[5] == 1);
  CHECK_NEAR(lin.step[0], 2, 1e-14);
  CHECK_NEAR(lin.step[1], 2, 1e-14);
  CHECK_NEAR(lin.sse, 20, 0);
  CHECK_NEAR(lin.linearized_sse, 0, 1e-25);
  CHECK_NEAR(lin.gradient_inf, 6, 0);
  datamunge_algorithms_GaussNewtonLinearization_clear(&lin);
  CHECK(lin.step == NULL);

  datamunge_algorithms_GaussNewtonModel numeric = {NULL, line, NULL};
  datamunge_algorithms_GaussNewtonResult r;
  CHECK_OK(datamunge_algorithms_gauss_newton(&numeric, xs, ys, 3, p0, 2, 100, 1e-12, &r));
  CHECK_NEAR(r.params[0], 2, 1e-9);
  CHECK_NEAR(r.params[1], 2, 1e-9);
  CHECK(r.step_tolerance_met && r.iterations >= 1 && r.history_count == (size_t)r.iterations + 1);
  CHECK(r.history[0].step_norm == 0 && r.history[0].params[0] == 0);
  datamunge_algorithms_GaussNewtonResult_clear(&r);

  /* Exponential decay: exact data, analytic-free fit, with a call count. */
  double ex[6], ey[6];
  for (int i = 0; i < 6; ++i) {
    ex[i] = i;
    ey[i] = 3 * exp(-0.5 * i);
  }
  int calls = 0;
  datamunge_algorithms_GaussNewtonModel e = {&calls, expo, NULL};
  const double e0[2] = {2.5, -0.4};
  CHECK_OK(datamunge_algorithms_gauss_newton(&e, ex, ey, 6, e0, 2, 50, 1e-12, &r));
  CHECK_NEAR(r.params[0], 3, 1e-8);
  CHECK_NEAR(r.params[1], -0.5, 1e-8);
  CHECK(r.sse < 1e-20);
  /* m (1 + 2 n) model calls per evaluated state. */
  CHECK(calls == (int)r.history_count * 6 * 5);
  datamunge_algorithms_GaussNewtonResult_clear(&r);

  /* Zero iterations evaluate the initial state only. */
  CHECK_OK(datamunge_algorithms_gauss_newton(&analytic, xs, ys, 3, p0, 2, 0, 1e-12, &r));
  CHECK(r.iterations == 0 && r.history_count == 1 && !r.step_tolerance_met && r.params[0] == 0);
  datamunge_algorithms_GaussNewtonResult_clear(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_gauss_newton(&analytic, xs, ys, 3, p0, 2, -1, 1e-12, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gauss_newton: max_iter>=0 and finite tol>0 required");
  CHECK_STATUS(datamunge_algorithms_gauss_newton_linearize(&analytic, xs, ys, 1, p0, 2, &lin),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gauss_newton: require equal nonempty x/y, and 1..observations parameters");
  const double same[3] = {1, 1, 1};
  CHECK_STATUS(datamunge_algorithms_gauss_newton_linearize(&analytic, same, ys, 3, p0, 2, &lin),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "gauss_newton: scaled Jacobian is numerically rank deficient");
  datamunge_algorithms_GaussNewtonModel bad = {NULL, failing, NULL};
  CHECK_STATUS(datamunge_algorithms_gauss_newton(&bad, xs, ys, 3, p0, 2, 5, 1e-12, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "model failed");
  return check_finish();
}
