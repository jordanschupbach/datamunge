/* C tests for datamunge/bayes/advi.h. */
#include <datamunge/bayes/advi.h>

#include <math.h>

#include "../check.h"

/* Independent N(1, 1) and N(-2, 0.25). */
typedef struct target {
  double gradient[2];
  int fail_gradient_size;
} target;

static datamunge_status evaluate(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = -0.5 * (x[0] - 1) * (x[0] - 1) - 2 * (x[1] + 2) * (x[1] + 2);
  return DATAMUNGE_OK;
}

static datamunge_status gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  target* t = self;
  (void)n;
  t->gradient[0] = -(x[0] - 1);
  t->gradient[1] = -4 * (x[1] + 2);
  *out = t->gradient;
  *size = t->fail_gradient_size ? 1 : 2;
  return DATAMUNGE_OK;
}

/* Exponential(2) on the positive half line: log p = -2 theta. */
static datamunge_status exp_eval(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = -2 * x[0];
  return DATAMUNGE_OK;
}

static datamunge_status exp_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  double* g = self;
  (void)x;
  (void)n;
  g[0] = -2;
  *out = g;
  *size = 1;
  return DATAMUNGE_OK;
}

int main(void) {
  target t = {{0, 0}, 0};
  const datamunge_optim_DifferentiableFunction f = {&t, evaluate, gradient};
  datamunge_bayes_AdviOptions o = {DATAMUNGE_BAYES_ADVI_FAMILY_MEAN_FIELD, NULL, 0, 1, 100, 10000, 100, 0.01, 0.0, 50,
                                   1000, 1};
  const double x0[2] = {0, 0};
  datamunge_bayes_AdviResult r;
  CHECK_OK(datamunge_bayes_advi(f, x0, 2, &o, &r));
  CHECK(r.dim == 2 && r.draw_count == 1000 && r.elbo_count >= 1 && r.step_size > 0);
  CHECK_NEAR(r.mean[0], 1, 0.3);
  CHECK_NEAR(r.mean[1], -2, 0.3);
  CHECK_NEAR(r.cholesky[0], 1, 0.4);
  CHECK(r.cholesky[1] == 0 && r.elbo == r.elbo_history[r.elbo_count - 1]);
  datamunge_bayes_AdviResult_free(&r);

  o.family = DATAMUNGE_BAYES_ADVI_FAMILY_FULL_RANK;
  o.step_size = 0.1;
  CHECK_OK(datamunge_bayes_advi(f, x0, 2, &o, &r));
  CHECK(r.cholesky[0] > 0 && r.cholesky[3] > 0 && r.cholesky[1] == 0 && r.step_size == 0.1);
  datamunge_bayes_AdviResult_free(&r);

  double g[1];
  const datamunge_optim_DifferentiableFunction e = {g, exp_eval, exp_grad};
  const datamunge_bayes_ParameterSupport positive = {DATAMUNGE_BAYES_SUPPORT_KIND_LOWER, 0, 0};
  datamunge_bayes_AdviOptions pe = {DATAMUNGE_BAYES_ADVI_FAMILY_MEAN_FIELD, &positive, 1, 1, 100, 10000, 100, 0.01,
                                    0.0, 50, 2000, 3};
  const double one[1] = {1};
  CHECK_OK(datamunge_bayes_advi(e, one, 1, &pe, &r));
  double minimum = 1, mean = 0;
  for (size_t k = 0; k < r.draw_count; ++k) {
    if (r.draws[k] < minimum) minimum = r.draws[k];
    mean += r.draws[k] / (double)r.draw_count;
  }
  CHECK(minimum > 0 && mean > 0.2 && mean < 1.0);
  datamunge_bayes_AdviResult_free(&r);
  const double outside[1] = {-1};
  CHECK_STATUS(datamunge_bayes_advi(e, outside, 1, &pe, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "advi: initial value outside its support");

  CHECK_STATUS(datamunge_bayes_advi(f, x0, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "advi: empty initial value");
  o.eval_every = 0;
  CHECK_STATUS(datamunge_bayes_advi(f, x0, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "advi: bad options");
  o.eval_every = 100;
  t.fail_gradient_size = 1;
  CHECK_STATUS(datamunge_bayes_advi(f, x0, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "advi: gradient has the wrong length");
  o.step_size = 0;
  CHECK_STATUS(datamunge_bayes_advi(f, x0, 2, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "advi: every candidate step size diverged");
  CHECK(r.mean == NULL);
  return check_finish();
}
