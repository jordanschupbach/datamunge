/* C tests for algorithms/bisection.h. */
#include <datamunge/algorithms/bisection.h>
#include <math.h>

#include "../check.h"

static datamunge_status sq2(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x * x - 2;
  return DATAMUNGE_OK;
}
static datamunge_status lin(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x - 1;
  return DATAMUNGE_OK;
}
static datamunge_status bad(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x > 0.5 ? NAN : -1;
  return DATAMUNGE_OK;
}
static datamunge_status fail(void* ctx, double x, double* out) {
  int* calls = (int*)ctx;
  (void)x;
  (void)out;
  ++*calls;
  return datamunge_error(DATAMUNGE_IO_ERROR, "stop");
}

int main(void) {
  CHECK_STR(datamunge_algorithms_bisection_stop_name(DATAMUNGE_ALGORITHMS_BISECTION_INTERVAL), "interval");
  CHECK_STR(datamunge_algorithms_bisection_stop_name(DATAMUNGE_ALGORITHMS_BISECTION_EXACT_VALUE), "zero callback");
  CHECK_STR(datamunge_algorithms_bisection_stop_name((datamunge_algorithms_BisectionStop)42), "unknown");

  datamunge_algorithms_RootResult r;
  CHECK_OK(datamunge_algorithms_bisection(sq2, NULL, 1, 2, 1e-10, 200, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.root, sqrt(2.0), 1e-9);
  CHECK_OK(datamunge_algorithms_bisection(sq2, NULL, 2, 1, 1e-10, 200, &r)); /* reversed */
  CHECK(r.converged);
  CHECK_OK(datamunge_algorithms_bisection(sq2, NULL, 2, 3, 1e-10, 200, &r)); /* no bracket */
  CHECK(!r.converged && r.root == 0 && r.iterations == 0);

  const datamunge_algorithms_BisectionOptions opt = {1e-10, 0, 200};
  datamunge_algorithms_BisectionTrace t;
  CHECK_OK(datamunge_algorithms_bisection_trace(lin, NULL, 0, 2, opt, 1, &t));
  CHECK(t.result.converged && t.result.root == 1 && t.evaluations == 3);
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_BISECTION_EXACT_VALUE && t.step_count == 1);
  CHECK(t.steps[0].midpoint == 1 && t.steps[0].radius == 1);
  datamunge_algorithms_BisectionTrace_free(&t);
  CHECK_OK(datamunge_algorithms_bisection_trace(sq2, NULL, 1, 2, opt, 1, &t));
  CHECK(t.steps[0].midpoint == 1.5 && t.steps[0].radius == 0.5);
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_BISECTION_INTERVAL && t.step_count == (size_t)t.result.iterations);
  datamunge_algorithms_BisectionTrace_free(&t);
  CHECK_OK(datamunge_algorithms_bisection_trace(lin, NULL, 1, 3, opt, 1, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_BISECTION_ENDPOINT && t.radius == 0 && t.evaluations == 1);
  datamunge_algorithms_BisectionTrace_free(&t);
  CHECK_OK(datamunge_algorithms_bisection_trace(lin, NULL, 2, 3, opt, 1, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_BISECTION_NO_BRACKET && isinf(t.radius) && t.step_count == 0);
  datamunge_algorithms_BisectionTrace_free(&t);

  const datamunge_algorithms_BisectionOptions badopt = {0, 0, 200};
  CHECK_STATUS(datamunge_algorithms_bisection_trace(lin, NULL, 0, 2, badopt, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bisection: finite endpoints and valid positive position/budget required");
  CHECK_STATUS(datamunge_algorithms_bisection(NULL, NULL, 0, 2, 1e-10, 200, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_bisection(lin, NULL, 0, INFINITY, 1e-10, 200, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_bisection(bad, NULL, 0, 1, 1e-10, 200, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "bisection: callback returned a nonfinite value");
  int calls = 0;
  CHECK_STATUS(datamunge_algorithms_bisection(fail, &calls, 0, 1, 1e-10, 200, &r), DATAMUNGE_IO_ERROR);
  CHECK(calls == 1);
  datamunge_algorithms_BisectionTrace_free(NULL);
  return check_finish();
}
