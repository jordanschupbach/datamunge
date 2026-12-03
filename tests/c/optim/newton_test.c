/* C tests for optim/newton (damped Newton on quadratics). */
#include <datamunge/optim/newton.h>

#include "../check.h"

/** f(x) = 0.5 x'Ax - b'x with a 2x2 symmetric A (minimizer A^{-1} b). */
typedef struct Quad2 {
  double a[4];
  double b[2];
  double grad[3];
  double hess[6];
  size_t rows, cols;
  int fail_after;
  int calls;
} Quad2;

static datamunge_status q_eval(void* self, const double* x, size_t n, double* value) {
  Quad2* q = (Quad2*)self;
  (void)n;
  if (q->fail_after >= 0 && q->calls++ >= q->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  *value = 0.5 * (x[0] * (q->a[0] * x[0] + q->a[1] * x[1]) + x[1] * (q->a[2] * x[0] + q->a[3] * x[1])) -
           q->b[0] * x[0] - q->b[1] * x[1];
  return DATAMUNGE_OK;
}

static datamunge_status q_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Quad2* q = (Quad2*)self;
  q->grad[0] = q->a[0] * x[0] + q->a[1] * x[1] - q->b[0];
  q->grad[1] = q->a[2] * x[0] + q->a[3] * x[1] - q->b[1];
  *out = q->grad;
  *size = n;
  return DATAMUNGE_OK;
}

static datamunge_status q_hess(void* self, const double* x, size_t n, const double** out, size_t* rows, size_t* cols) {
  Quad2* q = (Quad2*)self;
  (void)x;
  (void)n;
  memcpy(q->hess, q->a, sizeof q->a);
  *out = q->hess;
  *rows = q->rows;
  *cols = q->cols;
  return DATAMUNGE_OK;
}

int main(void) {
  Quad2 q = {{4.0, 1.0, 1.0, 3.0}, {1.0, 2.0}, {0}, {0}, 2, 2, -1, 0};
  datamunge_optim_HessianFunction f = {&q, q_eval, q_grad, q_hess};
  datamunge_optim_NewtonOptions o = datamunge_optim_NewtonOptions_default();
  double x[2] = {5.0, -7.0};
  double value = 0.0;

  CHECK(o.max_iterations == 100 && o.tolerance == 1e-8 && o.damping == 1e-10);

  /* A quadratic is solved in one (barely damped) step: x* = A^{-1} b = (1/11, 7/11). */
  CHECK_OK(datamunge_optim_Newton_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.0 / 11.0, 1e-9);
  CHECK_NEAR(x[1], 7.0 / 11.0, 1e-9);
  CHECK_NEAR(value, -0.5 * (1.0 / 11.0 + 14.0 / 11.0), 1e-12);

  /* Zero iterations: the start and its value come back. */
  {
    datamunge_optim_NewtonOptions z = o;
    double y[2] = {1.0, 0.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_Newton_optimize(&z, &f, y, 2, &value));
    CHECK(y[0] == 1.0 && y[1] == 0.0);
    CHECK(value == 2.0 - 1.0);
  }

  /* A singular Hessian without damping. */
  {
    datamunge_optim_NewtonOptions s = o;
    Quad2 z = q;
    datamunge_optim_HessianFunction g = {&z, q_eval, q_grad, q_hess};
    double y[2] = {1.0, 1.0};
    z.a[0] = z.a[1] = z.a[2] = z.a[3] = 1.0;
    s.damping = 0.0;
    CHECK_STATUS(datamunge_optim_Newton_optimize(&s, &g, y, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Newton: singular Hessian");
  }

  /* A Hessian of the wrong shape. */
  q.cols = 1;
  x[0] = 5.0;
  CHECK_STATUS(datamunge_optim_Newton_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Newton: Hessian has wrong dimension");
  q.cols = 2;
  q.rows = 1;
  CHECK_STATUS(datamunge_optim_Newton_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  q.rows = 2;

  /* Callback failures propagate unchanged. */
  q.fail_after = 0;
  q.calls = 0;
  x[0] = 5.0;
  CHECK_STATUS(datamunge_optim_Newton_optimize(&o, &f, x, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");

  return check_finish();
}
