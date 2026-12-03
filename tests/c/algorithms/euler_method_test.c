/* C tests for datamunge/algorithms/euler_method.h. */
#include <datamunge/algorithms/euler_method.h>

#include <math.h>
#include <stdint.h>

#include "../check.h"

static datamunge_status growth(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  int* calls = user;
  ++*calls;
  for (size_t i = 0; i < dim; ++i) dydt[i] = y[i];
  return DATAMUNGE_OK;
}

static datamunge_status bad(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  (void)y;
  (void)user;
  for (size_t i = 0; i < dim; ++i) dydt[i] = NAN;
  return DATAMUNGE_OK;
}

static datamunge_status fails(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  (void)y;
  (void)dim;
  (void)dydt;
  (void)user;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "rhs failed");
}

int main(void) {
  int calls = 0;
  const double y0[2] = {1, 2};
  datamunge_algorithms_EulerOutcome o;
  CHECK_OK(datamunge_algorithms_euler_method_work(growth, &calls, y0, 2, 0, 1, 2, &o));
  CHECK(calls == 2 && o.step_size == 0.5 && o.solution.count == 3 && o.solution.dim == 2);
  CHECK(o.solution.t[0] == 0 && o.solution.t[1] == 0.5 && o.solution.t[2] == 1);
  CHECK(o.solution.y[2] == 1.5 && o.solution.y[4] == 2.25 && o.solution.y[5] == 4.5);
  CHECK(o.work.rhs_calls == 2 && o.work.steps == 2 && o.work.scalar_updates == 4);
  datamunge_algorithms_EulerOutcome_free(&o);
  CHECK(o.solution.t == NULL);

  datamunge_algorithms_EulerTrace t;
  CHECK_OK(datamunge_algorithms_euler_method_trace(growth, &calls, y0, 1, 1, 0, 4, 0, &t));
  CHECK(t.outcome.step_size == -0.25 && t.derivative_count == 4 && t.derivatives[0] == 1 && t.derivatives[1] == 0.75);
  CHECK(t.captured_entries == 18 && t.outcome.solution.t[4] == 0);
  datamunge_algorithms_EulerTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_euler_method_trace(growth, &calls, y0, 1, 0, 1, 4, 17, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euler capture limit exceeded");

  size_t n = 0;
  CHECK_OK(datamunge_algorithms_euler_trace_size(3, 5, &n));
  CHECK(n == 44);
  CHECK_STATUS(datamunge_algorithms_euler_trace_size(0, 5, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Euler needs nonempty state and positive steps");
  CHECK_STATUS(datamunge_algorithms_euler_trace_size(SIZE_MAX, 5, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euler count overflow");

  CHECK_STATUS(datamunge_algorithms_euler_method_work(NULL, NULL, y0, 1, 0, 1, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Euler requires a callback and finite endpoints");
  CHECK_STATUS(datamunge_algorithms_euler_method_work(bad, NULL, y0, 1, 0, 1, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Euler derivative must be finite");
  CHECK(o.solution.t == NULL && o.solution.y == NULL);
  CHECK_STATUS(datamunge_algorithms_euler_method_work(fails, NULL, y0, 1, 0, 1, 2, &o), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "rhs failed");
  CHECK_STATUS(datamunge_algorithms_euler_method_work(growth, &calls, y0, 1, 1, nextafter(1.0, 2.0), 5, &o),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Euler rounded time grid cannot advance");
  const double huge[1] = {1.5e308};
  CHECK_STATUS(datamunge_algorithms_euler_method_work(growth, &calls, huge, 1, 0, 1, 1, &o), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Euler state update overflow");
  return check_finish();
}
