/* C tests for optim/proximal_gradient (ISTA on a lasso-style objective). */
#include <datamunge/optim/proximal_gradient.h>

#include "../check.h"

/** 0.5 ||x - t||^2 + lambda ||x||_1; minimizer soft(t, lambda). */
typedef struct Lasso {
  double t[3];
  double lambda;
  double grad[3];
  double prox[4];
  size_t prox_size_delta; /* 1: return one value too many */
  int fail_after;
  int calls;
} Lasso;

static datamunge_status l_eval(void* self, const double* x, size_t n, double* value) {
  Lasso* l = (Lasso*)self;
  double s = 0.0;
  size_t i;
  if (l->fail_after >= 0 && l->calls++ >= l->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  for (i = 0; i < n; ++i) s += 0.5 * (x[i] - l->t[i]) * (x[i] - l->t[i]) + l->lambda * fabs(x[i]);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status l_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Lasso* l = (Lasso*)self;
  size_t i;
  for (i = 0; i < n; ++i) l->grad[i] = x[i] - l->t[i];
  *out = l->grad;
  *size = n;
  return DATAMUNGE_OK;
}

static datamunge_status l_prox(void* self, const double* p, size_t n, double step, const double** out, size_t* size) {
  Lasso* l = (Lasso*)self;
  const double k = step * l->lambda;
  size_t i;
  for (i = 0; i < n; ++i) l->prox[i] = p[i] > k ? p[i] - k : (p[i] < -k ? p[i] + k : 0.0);
  l->prox[n] = 0.0;
  *out = l->prox;
  *size = n + l->prox_size_delta;
  return DATAMUNGE_OK;
}

int main(void) {
  Lasso l = {{2.0, -0.5, -3.0}, 1.0, {0}, {0}, 0, -1, 0};
  datamunge_optim_ProximalFunction f = {&l, l_eval, l_grad, l_prox};
  datamunge_optim_ProximalGradientOptions o = datamunge_optim_ProximalGradientOptions_default();
  double x[3] = {0.0, 0.0, 0.0};
  double value = 0.0;

  CHECK(o.step_size == 0.01 && o.max_iterations == 10000 && o.tolerance == 1e-8);

  /* Step 1 is exact for this objective: one proximal step lands on soft(t, 1) = (1, 0, -2). */
  o.step_size = 1.0;
  CHECK_OK(datamunge_optim_ProximalGradient_optimize(&o, &f, x, 3, &value));
  CHECK(x[0] == 1.0 && x[1] == 0.0 && x[2] == -2.0);
  CHECK_NEAR(value, 0.5 + 0.125 + 0.5 + 1.0 + 2.0, 1e-15);

  /* A smaller step converges to the same point. */
  o.step_size = 0.1;
  x[0] = x[1] = x[2] = 5.0;
  CHECK_OK(datamunge_optim_ProximalGradient_optimize(&o, &f, x, 3, &value));
  CHECK_NEAR(x[0], 1.0, 1e-6);
  CHECK(x[1] == 0.0);
  CHECK_NEAR(x[2], -2.0, 1e-6);

  /* Zero iterations: the start and its value come back. */
  {
    datamunge_optim_ProximalGradientOptions z = o;
    double y[1] = {2.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_ProximalGradient_optimize(&z, &f, y, 1, &value));
    CHECK(y[0] == 2.0 && value == 2.0);
  }

  /* Validation. */
  {
    datamunge_optim_ProximalGradientOptions bad = o;
    bad.step_size = 0.0;
    CHECK_STATUS(datamunge_optim_ProximalGradient_optimize(&bad, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ProximalGradient: step_size must be positive");
  }

  /* A proximal result of the wrong length. */
  l.prox_size_delta = 1;
  CHECK_STATUS(datamunge_optim_ProximalGradient_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ProximalGradient: proximal returned wrong dimension");
  l.prox_size_delta = 0;

  /* Callback failures propagate unchanged. */
  l.fail_after = 0;
  l.calls = 0;
  CHECK_STATUS(datamunge_optim_ProximalGradient_optimize(&o, &f, x, 3, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");

  return check_finish();
}
