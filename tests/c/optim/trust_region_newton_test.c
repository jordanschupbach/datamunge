/** @file trust_region_newton_test.c
 *  @brief C tests for the Cauchy-point trust-region Newton iteration (trust_region_newton.h). */
#include "../check.h"

#include <datamunge/optim/trust_region_newton.h>

/** @brief f(x) = x0^2 + 4 x1^2 - 2 x0 with its gradient and Hessian (minimum -1 at (1, 0)). */
typedef struct Quadratic {
  double g[2];       /**< Gradient storage. */
  double h[4];       /**< Hessian storage. */
  size_t hess_rows;  /**< Rows reported by the Hessian. */
  int fail_gradient; /**< Fail the gradient callback. */
} Quadratic;

static datamunge_status q_eval(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = x[0] * x[0] + 4.0 * x[1] * x[1] - 2.0 * x[0];
  return DATAMUNGE_OK;
}

static datamunge_status q_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Quadratic* q = (Quadratic*)self;
  (void)n;
  if (q->fail_gradient > 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gradient failed");
  q->g[0] = 2.0 * x[0] - 2.0;
  q->g[1] = 8.0 * x[1];
  *out = q->g;
  *size = q->fail_gradient < 0 ? 1 : 2;
  return DATAMUNGE_OK;
}

static datamunge_status q_hess(void* self, const double* x, size_t n, const double** out, size_t* rows,
                               size_t* cols) {
  Quadratic* q = (Quadratic*)self;
  (void)x;
  (void)n;
  q->h[0] = 2.0;
  q->h[1] = 0.0;
  q->h[2] = 0.0;
  q->h[3] = 8.0;
  *out = q->h;
  *rows = q->hess_rows;
  *cols = 2;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_TrustRegionNewtonOptions o = datamunge_optim_TrustRegionNewtonOptions_default();
  Quadratic q = {{0, 0}, {0, 0, 0, 0}, 2, 0};
  datamunge_optim_HessianFunction f = {&q, q_eval, q_grad, q_hess};
  double x[2] = {3.0, 1.0}, value = 0.0;

  CHECK(o.initial_radius == 1.0 && o.max_radius == 1000.0 && o.max_iterations == 200 && o.tolerance == 1e-8);

  CHECK_OK(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.0, 1e-7);
  CHECK_NEAR(x[1], 0.0, 1e-7);
  CHECK_NEAR(value, -1.0, 1e-12);

  /* Zero iterations: the objective at the start. */
  o.max_iterations = 0;
  x[0] = 3.0;
  x[1] = 1.0;
  CHECK_OK(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value));
  CHECK(value == 9.0 + 4.0 - 6.0 && x[0] == 3.0 && x[1] == 1.0);

  /* One iteration: radius 1 clips the Cauchy step g'g / g'Hg. */
  o.max_iterations = 1;
  x[0] = 3.0;
  x[1] = 0.0; /* g = (4, 0), gHg = 32, Cauchy step 0.5 (length 2) clipped to 1/4. */
  CHECK_OK(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value));
  CHECK(x[0] == 2.0 && x[1] == 0.0 && value == 0.0);

  /* Errors. */
  o = datamunge_optim_TrustRegionNewtonOptions_default();
  o.initial_radius = 0.0;
  CHECK_STATUS(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TrustRegionNewton: initial_radius must be positive");
  o.initial_radius = 1.0;
  q.hess_rows = 1;
  CHECK_STATUS(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TrustRegionNewton: hessian returned 1 x 2 for 2 coordinates");
  q.hess_rows = 2;
  q.fail_gradient = -1;
  CHECK_STATUS(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TrustRegionNewton: gradient returned 1 values for 2 coordinates");
  q.fail_gradient = 1;
  CHECK_STATUS(datamunge_optim_TrustRegionNewton_optimize(&o, &f, x, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "gradient failed");
  return check_finish();
}
