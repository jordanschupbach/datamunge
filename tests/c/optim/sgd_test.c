/* C tests for optim/sgd (stochastic gradient descent on a sum of quadratic terms). */
#include <datamunge/optim/sgd.h>

#include "../check.h"

/** Sum of terms 0.5 * ||x - a_k||^2 (a_k broadcast to every coordinate); minimizer mean(a). */
typedef struct Terms {
  double a[4];
  size_t count;
  double grad[4];
  size_t short_by;
  int fail_after;
  int calls;
} Terms;

static datamunge_status terms_term(void* self, const double* x, size_t n, size_t k, double* value) {
  const Terms* t = (const Terms*)self;
  double s = 0.0;
  size_t j;
  for (j = 0; j < n; ++j) s += 0.5 * (x[j] - t->a[k]) * (x[j] - t->a[k]);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status terms_eval(void* self, const double* x, size_t n, double* value) {
  Terms* t = (Terms*)self;
  double s = 0.0, v = 0.0;
  size_t k;
  if (t->fail_after >= 0 && t->calls++ >= t->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  for (k = 0; k < t->count; ++k) {
    terms_term(self, x, n, k, &v);
    s += v;
  }
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status terms_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Terms* t = (Terms*)self;
  size_t j, k;
  for (j = 0; j < n; ++j) {
    t->grad[j] = 0.0;
    for (k = 0; k < t->count; ++k) t->grad[j] += x[j] - t->a[k];
  }
  *out = t->grad;
  *size = n;
  return DATAMUNGE_OK;
}

static datamunge_status terms_count(void* self, size_t* count) {
  *count = ((const Terms*)self)->count;
  return DATAMUNGE_OK;
}

static datamunge_status terms_grad_term(void* self, const double* x, size_t n, size_t k, const double** out,
                                        size_t* size) {
  Terms* t = (Terms*)self;
  size_t j;
  for (j = 0; j < n; ++j) t->grad[j] = x[j] - t->a[k];
  *out = t->grad;
  *size = n - t->short_by;
  return DATAMUNGE_OK;
}

int main(void) {
  Terms t = {{1.0, 2.0, 3.0, 6.0}, 4, {0}, 0, -1, 0};
  datamunge_optim_DifferentiableSeparableFunction f = {&t, terms_eval, terms_grad, terms_count, terms_term,
                                                        terms_grad_term};
  datamunge_optim_SGDOptions o = datamunge_optim_SGDOptions_default();
  double x[3] = {0.0, 0.0, 0.0};
  double value = -1.0;
  o.step_size = 0.1;
  o.max_epochs = 500;
  o.batch_size = 2;
  o.tolerance = 1e-14;

  /* Convergence to the mean of the term centres (3). */
  CHECK_OK(datamunge_optim_SGD_optimize(&o, &f, x, 3, &value));
  CHECK_NEAR(x[0], 3.0, 5e-2);
  CHECK_NEAR(x[1], 3.0, 5e-2);
  CHECK_NEAR(x[2], 3.0, 5e-2);
  CHECK_NEAR(value, 3.0 * 0.5 * (4.0 + 1.0 + 0.0 + 9.0), 1e-2);

  /* Seeded: equal seeds reproduce the run bit for bit. */
  {
    double y1[3] = {-1.0, 0.5, 7.0}, y2[3] = {-1.0, 0.5, 7.0}, v1 = 0.0, v2 = 0.0;
    datamunge_optim_SGDOptions s = o;
    s.max_epochs = 3;
    CHECK_OK(datamunge_optim_SGD_optimize(&s, &f, y1, 3, &v1));
    CHECK_OK(datamunge_optim_SGD_optimize(&s, &f, y2, 3, &v2));
    CHECK(memcmp(y1, y2, sizeof y1) == 0 && v1 == v2);
  }

  /* Zero iterations: the start and its value come back. */
  {
    datamunge_optim_SGDOptions z = o;
    double y[1] = {4.0};
    z.max_epochs = 0;
    CHECK_OK(datamunge_optim_SGD_optimize(&z, &f, y, 1, &value));
    CHECK(y[0] == 4.0);
    CHECK(value == 0.5 * (9.0 + 4.0 + 1.0 + 4.0));
  }

  /* Unshuffled full-batch SGD is gradient descent on the mean term: one epoch from 0 with
     step 1 lands exactly on the mean. */
  {
    datamunge_optim_SGDOptions g = o;
    double y[2] = {0.0, 0.0};
    g.shuffle = 0;
    g.batch_size = 4;
    g.step_size = 1.0;
    g.max_epochs = 1;
    CHECK_OK(datamunge_optim_SGD_optimize(&g, &f, y, 2, &value));
    CHECK(y[0] == 3.0 && y[1] == 3.0);
    CHECK(value == 2.0 * 0.5 * (4.0 + 1.0 + 0.0 + 9.0));
  }

  /* Option validation, with the C++ messages. */
  {
    datamunge_optim_SGDOptions bad = o;
    bad.batch_size = 0;
    CHECK_STATUS(datamunge_optim_SGD_optimize(&bad, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "SGD: batch_size must be positive");
  }

  /* No terms. */
  t.count = 0;
  CHECK_STATUS(datamunge_optim_SGD_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SGD::optimize: function has zero terms");
  t.count = 4;

  /* A short term gradient is rejected. */
  t.short_by = 1;
  x[0] = x[1] = x[2] = 0.0;
  CHECK_STATUS(datamunge_optim_SGD_optimize(&o, &f, x, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "returned 2 values for 3 coordinates");
  t.short_by = 0;

  /* Callback failures propagate unchanged. */
  t.fail_after = 1;
  t.calls = 0;
  x[0] = x[1] = x[2] = 0.0;
  CHECK_STATUS(datamunge_optim_SGD_optimize(&o, &f, x, 3, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  t.fail_after = -1;

  return check_finish();
}
