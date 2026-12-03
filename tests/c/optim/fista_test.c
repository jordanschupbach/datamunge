/* C tests for optim/fista: lasso-type min 0.5 |x - b|^2 + lambda |x|_1 (soft thresholding). */
#include <datamunge/optim/fista.h>

#include "../check.h"

typedef struct Lasso {
  double b[3];
  double lambda;
  double grad[3];
  double prox[3];
  size_t prox_size;
} Lasso;

static datamunge_status eval(void* self, const double* x, size_t n, double* value) {
  Lasso* l = (Lasso*)self;
  double s = 0.0;
  size_t i;
  for (i = 0; i < n; ++i)
    s += 0.5 * (x[i] - l->b[i]) * (x[i] - l->b[i]) + l->lambda * fabs(x[i]);
  *value = s;
  return DATAMUNGE_OK;
}
static datamunge_status
grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Lasso* l = (Lasso*)self;
  size_t i;
  for (i = 0; i < n; ++i)
    l->grad[i] = x[i] - l->b[i];
  *out  = l->grad;
  *size = n;
  return DATAMUNGE_OK;
}
static datamunge_status
prox(void* self, const double* p, size_t n, double step, const double** out, size_t* size) {
  Lasso*       l = (Lasso*)self;
  const double t = l->lambda * step;
  size_t       i;
  for (i = 0; i < n; ++i)
    l->prox[i] = p[i] > t ? p[i] - t : (p[i] < -t ? p[i] + t : 0.0);
  *out  = l->prox;
  *size = l->prox_size ? l->prox_size : n;
  return DATAMUNGE_OK;
}

int main(void) {
  Lasso                            l     = {{3.0, -0.2, -2.0}, 0.5, {0}, {0}, 0};
  datamunge_optim_ProximalFunction f     = {&l, eval, grad, prox};
  datamunge_optim_FISTAOptions     o     = datamunge_optim_FISTAOptions_default();
  double                           x[3]  = {0.0, 0.0, 0.0};
  double                           value = 0.0;
  CHECK(o.step_size == 0.01 && o.max_iterations == 10000 && o.tolerance == 1e-8);
  o.step_size = 0.5;
  o.tolerance = 1e-12;
  CHECK_OK(datamunge_optim_FISTA_optimize(&o, &f, x, 3, &value));
  /* Solution: soft-threshold of b at lambda. */
  CHECK_NEAR(x[0], 2.5, 1e-8);
  CHECK(x[1] == 0.0);
  CHECK_NEAR(x[2], -1.5, 1e-8);
  CHECK_NEAR(value, 0.125 + 0.02 + 0.125 + 0.5 * (2.5 + 1.5), 1e-8);

  o.step_size = 0.0;
  CHECK_STATUS(datamunge_optim_FISTA_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FISTA: step_size must be positive");

  o.step_size = 0.5;
  l.prox_size = 2;
  CHECK_STATUS(datamunge_optim_FISTA_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "ProximalFunction::proximal returned 2 values for 3 coordinates");
  return check_finish();
}
