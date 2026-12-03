/* C tests for optim/interior_point (log-barrier gradient method). */
#include <datamunge/optim/interior_point.h>

#include "../check.h"

/** min (x - t)^2 subject to x - u < 0 (one variable, one inequality). */
typedef struct Box {
  double t, u;
  double grad[1];
  double c[1];
  double jac[1];
  size_t cols;
  int fail_after;
  int calls;
} Box;

static datamunge_status b_eval(void* self, const double* x, size_t n, double* value) {
  Box* b = (Box*)self;
  (void)n;
  if (b->fail_after >= 0 && b->calls++ >= b->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  *value = (x[0] - b->t) * (x[0] - b->t);
  return DATAMUNGE_OK;
}

static datamunge_status b_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Box* b = (Box*)self;
  b->grad[0] = 2.0 * (x[0] - b->t);
  *out = b->grad;
  *size = n;
  return DATAMUNGE_OK;
}

static datamunge_status b_ineq(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Box* b = (Box*)self;
  (void)n;
  b->c[0] = x[0] - b->u;
  *out = b->c;
  *size = 1;
  return DATAMUNGE_OK;
}

static datamunge_status b_jac(void* self, const double* x, size_t n, const double** out, size_t* rows, size_t* cols) {
  Box* b = (Box*)self;
  (void)x;
  (void)n;
  b->jac[0] = 1.0;
  *out = b->jac;
  *rows = 1;
  *cols = b->cols;
  return DATAMUNGE_OK;
}

int main(void) {
  Box b = {3.0, 1.0, {0}, {0}, {0}, 1, -1, 0};
  datamunge_optim_InequalityConstrainedFunction f = {&b, b_eval, b_grad, b_ineq, b_jac};
  datamunge_optim_InteriorPointOptions o = datamunge_optim_InteriorPointOptions_default();
  double x[1] = {0.0};
  double value = 0.0;

  CHECK(o.step_size == 0.01 && o.initial_barrier == 1.0 && o.barrier_decay == 0.1 && o.max_outer_iterations == 20 &&
        o.inner_iterations == 200);

  /* The constrained minimum sits on the boundary x = 1, approached from inside. */
  o.step_size = 0.1;
  o.max_outer_iterations = 8;
  CHECK_OK(datamunge_optim_InteriorPoint_optimize(&o, &f, x, 1, &value));
  CHECK(x[0] < 1.0);
  CHECK_NEAR(x[0], 1.0, 1e-3);
  CHECK_NEAR(value, 4.0, 1e-2);

  /* An inactive constraint leaves the unconstrained minimum. */
  b.u = 10.0;
  x[0] = 0.0;
  CHECK_OK(datamunge_optim_InteriorPoint_optimize(&o, &f, x, 1, &value));
  CHECK_NEAR(x[0], 3.0, 1e-4);
  b.u = 1.0;

  /* Infeasible start. */
  x[0] = 2.0;
  CHECK_STATUS(datamunge_optim_InteriorPoint_optimize(&o, &f, x, 1, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "InteriorPoint: starting point must be strictly feasible");

  /* No iterations: just the evaluation, even at an infeasible point. */
  {
    datamunge_optim_InteriorPointOptions z = o;
    z.max_outer_iterations = 0;
    CHECK_OK(datamunge_optim_InteriorPoint_optimize(&z, &f, x, 1, &value));
    CHECK(x[0] == 2.0 && value == 1.0);
  }

  /* A Jacobian narrower than the coordinates. */
  b.cols = 0;
  x[0] = 0.0;
  CHECK_STATUS(datamunge_optim_InteriorPoint_optimize(&o, &f, x, 1, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "InteriorPoint: inequality Jacobian has wrong dimension");
  b.cols = 1;

  /* Callback failures propagate unchanged. */
  b.fail_after = 0;
  b.calls = 0;
  CHECK_STATUS(datamunge_optim_InteriorPoint_optimize(&o, &f, x, 1, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");

  return check_finish();
}
