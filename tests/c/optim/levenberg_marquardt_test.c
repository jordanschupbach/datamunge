/* C tests for optim/levenberg_marquardt (damped Gauss-Newton on residuals). */
#include <datamunge/optim/levenberg_marquardt.h>

#include "../check.h"

/** Line fit r_i = y_i - (x0 + x1 t_i) over four points, or Rosenbrock residuals. */
typedef struct Fit {
  int rosenbrock;
  double t[4], y[4];
  double r[4];
  double jac[8];
  size_t cols_short;
  int fail_after;
  int calls;
} Fit;

static datamunge_status f_res(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Fit* f = (Fit*)self;
  size_t i;
  (void)n;
  if (f->fail_after >= 0 && f->calls++ >= f->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  if (f->rosenbrock) {
    f->r[0] = 10.0 * (x[1] - x[0] * x[0]);
    f->r[1] = 1.0 - x[0];
    *size = 2;
  } else {
    for (i = 0; i < 4; ++i) f->r[i] = f->y[i] - (x[0] + x[1] * f->t[i]);
    *size = 4;
  }
  *out = f->r;
  return DATAMUNGE_OK;
}

static datamunge_status f_jac(void* self, const double* x, size_t n, const double** out, size_t* rows, size_t* cols) {
  Fit* f = (Fit*)self;
  size_t i;
  (void)n;
  if (f->rosenbrock) {
    f->jac[0] = -20.0 * x[0];
    f->jac[1] = 10.0;
    f->jac[2] = -1.0;
    f->jac[3] = 0.0;
    *rows = 2;
  } else {
    for (i = 0; i < 4; ++i) {
      f->jac[2 * i] = -1.0;
      f->jac[2 * i + 1] = -f->t[i];
    }
    *rows = 4;
  }
  *out = f->jac;
  *cols = 2 - f->cols_short;
  return DATAMUNGE_OK;
}

int main(void) {
  Fit fit = {0, {0.0, 1.0, 2.0, 3.0}, {1.0, 3.0, 5.0, 7.0}, {0}, {0}, 0, -1, 0};
  datamunge_optim_ResidualFunction f = {&fit, f_res, f_jac};
  datamunge_optim_LevenbergMarquardtOptions o = datamunge_optim_LevenbergMarquardtOptions_default();
  double x[2] = {0.0, 0.0};
  double value = -1.0;

  CHECK(o.initial_damping == 1e-3 && o.max_iterations == 200 && o.tolerance == 1e-8);

  /* An exact line y = 1 + 2t. */
  CHECK_OK(datamunge_optim_LevenbergMarquardt_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.0, 1e-9);
  CHECK_NEAR(x[1], 2.0, 1e-9);
  CHECK(value >= 0.0 && value < 1e-18);

  /* Rosenbrock from the classic start. */
  fit.rosenbrock = 1;
  x[0] = -1.2;
  x[1] = 1.0;
  CHECK_OK(datamunge_optim_LevenbergMarquardt_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.0, 1e-6);
  CHECK_NEAR(x[1], 1.0, 1e-6);
  fit.rosenbrock = 0;

  /* Zero iterations: half the residual sum of squares at the start. */
  {
    datamunge_optim_LevenbergMarquardtOptions z = o;
    double y[2] = {0.0, 0.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_LevenbergMarquardt_optimize(&z, &f, y, 2, &value));
    CHECK(y[0] == 0.0 && value == 0.5 * (1.0 + 9.0 + 25.0 + 49.0));
  }

  /* Validation. */
  {
    datamunge_optim_LevenbergMarquardtOptions bad = o;
    bad.initial_damping = 0.0;
    CHECK_STATUS(datamunge_optim_LevenbergMarquardt_optimize(&bad, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LevenbergMarquardt: initial_damping must be positive");
  }

  /* A Jacobian narrower than the coordinates. */
  fit.cols_short = 1;
  CHECK_STATUS(datamunge_optim_LevenbergMarquardt_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LevenbergMarquardt: Jacobian has wrong dimension");
  fit.cols_short = 0;

  /* Callback failures propagate unchanged (the trial residuals). */
  fit.fail_after = 1;
  fit.calls = 0;
  x[0] = x[1] = 0.0;
  CHECK_STATUS(datamunge_optim_LevenbergMarquardt_optimize(&o, &f, x, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");

  return check_finish();
}
