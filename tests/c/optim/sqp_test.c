/* C tests for optim/sqp (projected gradient onto linear equality constraints). */
#include <datamunge/optim/sqp.h>

#include "../check.h"

/** min ||x - t||^2 subject to sum(x) = s (one linear constraint, optionally a wider Jacobian). */
typedef struct Plane {
  double t[3];
  double s;
  double grad[3];
  double c[1];
  double jac[8];
  size_t rows, cols;
  int fail_after;
  int calls;
} Plane;

static datamunge_status p_eval(void* self, const double* x, size_t n, double* value) {
  Plane* p = (Plane*)self;
  double v = 0.0;
  size_t i;
  if (p->fail_after >= 0 && p->calls++ >= p->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  for (i = 0; i < n; ++i) v += (x[i] - p->t[i]) * (x[i] - p->t[i]);
  *value = v;
  return DATAMUNGE_OK;
}

static datamunge_status p_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Plane* p = (Plane*)self;
  size_t i;
  for (i = 0; i < n; ++i) p->grad[i] = 2.0 * (x[i] - p->t[i]);
  *out = p->grad;
  *size = n;
  return DATAMUNGE_OK;
}

static datamunge_status p_cons(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Plane* p = (Plane*)self;
  size_t i;
  p->c[0] = -p->s;
  for (i = 0; i < n; ++i) p->c[0] += x[i];
  *out = p->c;
  *size = 1;
  return DATAMUNGE_OK;
}

static datamunge_status p_jac(void* self, const double* x, size_t n, const double** out, size_t* rows, size_t* cols) {
  Plane* p = (Plane*)self;
  size_t i;
  (void)x;
  (void)n;
  for (i = 0; i < 8; ++i) p->jac[i] = 1.0;
  *out = p->jac;
  *rows = p->rows;
  *cols = p->cols;
  return DATAMUNGE_OK;
}

int main(void) {
  Plane p = {{1.0, 2.0, 3.0}, 3.0, {0}, {0}, {0}, 1, 3, -1, 0};
  datamunge_optim_EqualityConstrainedFunction f = {&p, p_eval, p_grad, p_cons, p_jac};
  datamunge_optim_SQPOptions o = datamunge_optim_SQPOptions_default();
  double x[3] = {0.0, 0.0, 0.0};
  double value = 0.0;

  CHECK(o.step_size == 1.0 && o.regularization == 1e-6 && o.max_iterations == 200 && o.tolerance == 1e-8);

  /* Projection of t = (1, 2, 3) onto sum(x) = 3 is (0, 1, 2). */
  o.step_size = 0.25;
  o.regularization = 0.0;
  o.max_iterations = 500;
  CHECK_OK(datamunge_optim_SQP_optimize(&o, &f, x, 3, &value));
  CHECK_NEAR(x[0] + x[1] + x[2], 3.0, 1e-9);
  CHECK_NEAR(x[0], 0.0, 1e-6);
  CHECK_NEAR(x[1], 1.0, 1e-6);
  CHECK_NEAR(x[2], 2.0, 1e-6);
  CHECK_NEAR(value, 3.0, 1e-6);

  /* A wider Jacobian row counts in the row norm (as in C++): extra column of ones. */
  {
    double y[2] = {0.0, 0.0};
    datamunge_optim_SQPOptions one = o;
    one.max_iterations = 1;
    one.step_size = 0.0;
    p.cols = 3;
    p.s = 3.0;
    /* c = -3, row (1, 1, 1): step 3 / 3 per coordinate */
    CHECK_OK(datamunge_optim_SQP_optimize(&one, &f, y, 2, &value));
    CHECK_NEAR(y[0], 1.0, 1e-15);
    CHECK_NEAR(y[1], 1.0, 1e-15);
  }

  /* Zero iterations: only the final evaluation. */
  {
    datamunge_optim_SQPOptions z = o;
    double y[3] = {1.0, 1.0, 1.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_SQP_optimize(&z, &f, y, 3, &value));
    CHECK(y[0] == 1.0 && value == 0.0 + 1.0 + 4.0);
  }

  /* A Jacobian narrower than the coordinates. */
  p.cols = 2;
  CHECK_STATUS(datamunge_optim_SQP_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SQP: constraint Jacobian has wrong dimension");
  p.cols = 3;

  /* Callback failures propagate unchanged (the final evaluation). */
  p.fail_after = 0;
  p.calls = 0;
  CHECK_STATUS(datamunge_optim_SQP_optimize(&o, &f, x, 3, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");

  return check_finish();
}
