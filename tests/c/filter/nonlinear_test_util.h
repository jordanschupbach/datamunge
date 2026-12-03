/* Shared vector functions for the nonlinear filter C tests. */
#ifndef DATAMUNGE_TESTS_C_FILTER_NONLINEAR_TEST_UTIL_H
#define DATAMUNGE_TESTS_C_FILTER_NONLINEAR_TEST_UTIL_H

#include <datamunge/base/alloc.h>
#include <datamunge/filter/vector_function.h>

/** @brief State of a test function: y = scale * x (first out_size entries, zero padded); fails
 *         with DATAMUNGE_DOMAIN_ERROR on call number fail_at. */
typedef struct test_fn {
  double scale;
  size_t out_size; /* 0: same as the input */
  int calls;
  int fail_at;
} test_fn;

static datamunge_status test_fn_eval(void* self, const double* x, size_t n, double** out, size_t* out_size) {
  test_fn* t = (test_fn*)self;
  ++t->calls;
  if (t->calls == t->fail_at) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "test_fn failed");
  const size_t m = t->out_size ? t->out_size : n;
  double* y = (double*)datamunge_alloc((m ? m : 1) * sizeof(double));
  if (!y) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < m; ++i) y[i] = i < n ? t->scale * x[i] : 0.0;
  *out = y;
  *out_size = m;
  return DATAMUNGE_OK;
}

static datamunge_filter_VectorFunction test_fn_vf(test_fn* t) {
  datamunge_filter_VectorFunction v = {test_fn_eval, t};
  return v;
}

#endif
