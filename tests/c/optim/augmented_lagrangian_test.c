/* C tests for optim/augmented_lagrangian: min |x - t|^2 subject to x0 + x1 = 1. */
#include <datamunge/optim/augmented_lagrangian.h>

#include "../check.h"

typedef struct Problem {
  double grad[2];
  double c[1];
  double jac[2];
  size_t rows;
  int    fail;
} Problem;

static datamunge_status eval(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = (x[0] - 2.0) * (x[0] - 2.0) + x[1] * x[1];
  return DATAMUNGE_OK;
}
static datamunge_status
grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Problem* p = (Problem*)self;
  p->grad[0] = 2.0 * (x[0] - 2.0);
  p->grad[1] = 2.0 * x[1];
  *out       = p->grad;
  *size      = n;
  return DATAMUNGE_OK;
}
static datamunge_status
cons(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Problem* p = (Problem*)self;
  (void)n;
  if (p->fail)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "constraint failure");
  p->c[0] = x[0] + x[1] - 1.0;
  *out    = p->c;
  *size   = 1;
  return DATAMUNGE_OK;
}
static datamunge_status
jac(void* self, const double* x, size_t n, const double** out, size_t* rows, size_t* cols) {
  Problem* p = (Problem*)self;
  (void)x;
  p->jac[0] = 1.0;
  p->jac[1] = 1.0;
  *out      = p->jac;
  *rows     = p->rows;
  *cols     = n;
  return DATAMUNGE_OK;
}

int main(void) {
  Problem                                     p = {{0}, {0}, {0}, 1, 0};
  datamunge_optim_EqualityConstrainedFunction f = {&p, eval, grad, cons, jac};
  datamunge_optim_AugmentedLagrangianOptions  o =
      datamunge_optim_AugmentedLagrangianOptions_default();
  double x[2]  = {0.0, 0.0};
  double value = 0.0;
  CHECK(
      o.step_size == 0.01 && o.initial_penalty == 1.0 && o.max_outer_iterations == 50 &&
      o.inner_iterations == 200 && o.tolerance == 1e-8);

  /* Minimizer (1.5, -0.5), value 0.5. */
  o.max_outer_iterations = 200;
  o.inner_iterations     = 2000;
  o.tolerance            = 1e-6;
  CHECK_OK(datamunge_optim_AugmentedLagrangian_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.5, 1e-3);
  CHECK_NEAR(x[1], -0.5, 1e-3);
  CHECK_NEAR(value, 0.5, 1e-3);

  /* No iterations: value at the start. */
  {
    datamunge_optim_AugmentedLagrangianOptions z    = o;
    double                                     y[2] = {1.0, 1.0};
    z.max_outer_iterations                          = 0;
    CHECK_OK(datamunge_optim_AugmentedLagrangian_optimize(&z, &f, y, 2, &value));
    CHECK(value == 2.0 && y[0] == 1.0 && y[1] == 1.0);
  }

  /* Invalid controls. */
  {
    datamunge_optim_AugmentedLagrangianOptions bad = o;
    bad.initial_penalty                            = 0.0;
    CHECK_STATUS(
        datamunge_optim_AugmentedLagrangian_optimize(&bad, &f, x, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(), "AugmentedLagrangian: positive step_size and penalty required");
    bad           = o;
    bad.step_size = -1.0;
    CHECK_STATUS(
        datamunge_optim_AugmentedLagrangian_optimize(&bad, &f, x, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
  }

  /* A Jacobian with too few rows is rejected. */
  p.rows = 0;
  CHECK_STATUS(
      datamunge_optim_AugmentedLagrangian_optimize(&o, &f, x, 2, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "constraint_jacobian returned 0 x 2 for 1 constraints");
  p.rows = 1;

  /* Callback failure. */
  p.fail = 1;
  CHECK_STATUS(
      datamunge_optim_AugmentedLagrangian_optimize(&o, &f, x, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "constraint failure");
  return check_finish();
}
