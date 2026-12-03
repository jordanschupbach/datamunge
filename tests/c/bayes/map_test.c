/** @file map_test.c
 *  @brief The C MAP estimator: Gaussian posterior mode, defaults and callback failures. */
#include <datamunge/bayes/map.h>

#include "../check.h"

typedef struct Gauss {
  double mu[2];
  double g[2];
  int fail;
} Gauss;

static datamunge_status evaluate(void* self, const double* x, size_t n, double* value) {
  const Gauss* s = (const Gauss*)self;
  if (s->fail) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "posterior failed");
  double v = 0;
  for (size_t i = 0; i < n; ++i) v -= 0.5 * (i + 1.0) * (x[i] - s->mu[i]) * (x[i] - s->mu[i]);
  *value = v;
  return DATAMUNGE_OK;
}

static datamunge_status gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Gauss* s = (Gauss*)self;
  for (size_t i = 0; i < n; ++i) s->g[i] = -(i + 1.0) * (x[i] - s->mu[i]);
  *out = s->g;
  *size = n;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_bayes_MAPOptions d = datamunge_bayes_MAPOptions_default();
  CHECK(d.max_iterations == 500 && d.tolerance == 1e-8 && d.history_size == 10);
  Gauss s = {{1.5, -2.0}, {0, 0}, 0};
  const datamunge_optim_DifferentiableFunction f = {&s, evaluate, gradient};
  double x[2] = {10, 10}, value = -1;
  CHECK_OK(datamunge_bayes_map_optimize(NULL, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.5, 1e-6);
  CHECK_NEAR(x[1], -2.0, 1e-6);
  CHECK(value <= 0 && value > -1e-10);

  /* Zero iterations leave the start point and report its log posterior. */
  datamunge_bayes_MAPOptions o = d;
  o.max_iterations = 0;
  double y[2] = {0, 0};
  CHECK_OK(datamunge_bayes_map_optimize(&o, &f, y, 2, &value));
  CHECK(y[0] == 0 && y[1] == 0);
  CHECK_NEAR(value, -(0.5 * 2.25 + 4.0), 1e-12);

  s.fail = 1;
  CHECK_STATUS(datamunge_bayes_map_optimize(NULL, &f, y, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "posterior failed");
  return check_finish();
}
