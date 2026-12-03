/* C tests for optim/lbfgs (L-BFGS on a weighted quadratic). */
#include <datamunge/optim/lbfgs.h>

#include "../check.h"

/** Quadratic sum_i w_i (x_i - t_i)^2 with a configurable gradient length and failure. */
typedef struct Quad {
  double target[3];
  double weight[3];
  double grad[4];
  size_t short_by;
  int fail_after;
  int calls;
} Quad;

static datamunge_status quad_eval(void* self, const double* x, size_t n, double* value) {
  Quad* q = (Quad*)self;
  double s = 0.0;
  size_t i;
  if (q->fail_after >= 0 && q->calls++ >= q->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  for (i = 0; i < n; ++i) s += q->weight[i] * (x[i] - q->target[i]) * (x[i] - q->target[i]);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status quad_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Quad* q = (Quad*)self;
  size_t i;
  for (i = 0; i < n; ++i) q->grad[i] = 2.0 * q->weight[i] * (x[i] - q->target[i]);
  *out = q->grad;
  *size = n - q->short_by;
  return DATAMUNGE_OK;
}

int main(void) {
  Quad q = {{1.0, -2.0, 0.5}, {1.0, 2.0, 0.5}, {0}, 0, -1, 0};
  datamunge_optim_DifferentiableFunction f = {&q, quad_eval, quad_grad};
  datamunge_optim_LBFGSOptions o = datamunge_optim_LBFGSOptions_default();
  double x[3] = {0.0, 0.0, 0.0};
  double value = -1.0;
  o.tolerance = 1e-12;

  /* Convergence to the minimizer. */
  CHECK_OK(datamunge_optim_LBFGS_optimize(&o, &f, x, 3, &value));
  CHECK_NEAR(x[0], 1.0, 1e-6);
  CHECK_NEAR(x[1], -2.0, 1e-6);
  CHECK_NEAR(x[2], 0.5, 1e-6);
  CHECK(value >= 0.0 && value < 1e-4);

  /* Zero iterations: the start and its value come back. */
  {
    datamunge_optim_LBFGSOptions z = o;
    double y[2] = {3.0, 4.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_LBFGS_optimize(&z, &f, y, 2, &value));
    CHECK(y[0] == 3.0 && y[1] == 4.0);
    CHECK(value == 4.0 + 2.0 * 36.0);
  }

  /* Empty problem. */
  CHECK_OK(datamunge_optim_LBFGS_optimize(&o, &f, x, 0, &value));
  CHECK(value == 0.0);

  /* history_size 0 keeps no curvature pairs (steepest descent with the Wolfe search). */
  {
    datamunge_optim_LBFGSOptions h = o;
    double y[3] = {4.0, 4.0, 4.0};
    h.history_size = 0;
    CHECK_OK(datamunge_optim_LBFGS_optimize(&h, &f, y, 3, &value));
    CHECK_NEAR(y[0], 1.0, 1e-4);
    CHECK_NEAR(y[1], -2.0, 1e-4);
    CHECK(value < 1e-8);
  }

  /* A one-pair history evicts in a ring and still converges. */
  {
    datamunge_optim_LBFGSOptions h = o;
    double y[3] = {-5.0, 3.0, 2.0};
    h.history_size = 1;
    CHECK_OK(datamunge_optim_LBFGS_optimize(&h, &f, y, 3, &value));
    CHECK_NEAR(y[2], 0.5, 1e-5);
  }

  /* Option validation, with the C++ messages. */

  /* A short gradient is rejected. */
  q.short_by = 1;
  x[0] = x[1] = x[2] = 0.0;
  CHECK_STATUS(datamunge_optim_LBFGS_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DifferentiableFunction::gradient returned 2 values for 3 coordinates");
  q.short_by = 0;

  /* Callback failures propagate unchanged. */
  q.fail_after = 1;
  q.calls = 0;
  x[0] = x[1] = x[2] = 0.0;
  CHECK_STATUS(datamunge_optim_LBFGS_optimize(&o, &f, x, 3, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  q.fail_after = -1;

  return check_finish();
}
