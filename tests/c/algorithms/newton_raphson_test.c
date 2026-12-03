/* C tests for algorithms/newton_raphson.h. */
#include <datamunge/algorithms/newton_raphson.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

static datamunge_status f(void* c, double x, double* o) { (void)c; *o = x * x - 2; return DATAMUNGE_OK; }
static datamunge_status df(void* c, double x, double* o) { (void)c; *o = 2 * x; return DATAMUNGE_OK; }
static datamunge_status zero(void* c, double x, double* o) { (void)c; (void)x; *o = 0; return DATAMUNGE_OK; }
static datamunge_status inf_fn(void* c, double x, double* o) { (void)c; (void)x; *o = INFINITY; return DATAMUNGE_OK; }

int main(void) {
  CHECK_STR(datamunge_algorithms_newton_raphson_stop_name(DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ZERO_DERIVATIVE),
            "zero-derivative");
  CHECK_STR(datamunge_algorithms_newton_raphson_stop_name((datamunge_algorithms_NewtonRaphsonStop)9), "unknown");
  datamunge_algorithms_NewtonRaphsonRun r;
  CHECK_OK(datamunge_algorithms_newton_raphson_run(f, df, NULL, 2, 1e-12, 100, &r));
  CHECK(r.result.converged && r.stop == DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_RESIDUAL);
  CHECK_NEAR(r.result.root, sqrt(2.0), 1e-12);
  CHECK(r.function_calls == r.inspections && r.derivative_calls == r.updates && r.inspections == r.updates + 1);
  CHECK_OK(datamunge_algorithms_newton_raphson_run(f, zero, NULL, 2, 1e-12, 100, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ZERO_DERIVATIVE && !r.result.converged);
  CHECK_OK(datamunge_algorithms_newton_raphson_run(f, df, NULL, 2, 1e-12, 1, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT && r.result.root == 1.5 && r.result.iterations == 1);

  datamunge_algorithms_NewtonRaphsonTrace t;
  CHECK_OK(datamunge_algorithms_newton_raphson_trace(f, df, NULL, 2, 1e-12, 1, 0, &t));
  CHECK(t.initial == 2 && t.tolerance == 1e-12 && t.max_iterations == 1);
  CHECK(t.evaluation_count == 3 && t.step_count == 2 && t.captured_entries == 3 + 3 + 2);
  CHECK(t.steps[0].correction == 0.5 && t.steps[0].next == 1.5 && t.steps[0].updated);
  CHECK(t.steps[1].at_limit && !t.steps[1].derivative_evaluated && t.steps[1].x == 1.5);
  CHECK(t.evaluations[1].derivative && t.evaluations[1].value == 4);
  datamunge_algorithms_NewtonRaphsonTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_newton_raphson_trace(f, df, NULL, 2, 1e-12, 1, 7, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Newton: online capture policy");

  CHECK_STATUS(datamunge_algorithms_newton_raphson_run(f, NULL, NULL, 2, 1e-12, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Newton: complete finite controls/callables required");
  CHECK_STATUS(datamunge_algorithms_newton_raphson_run(f, df, NULL, 2, 1e-12, INT_MAX, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_newton_raphson_run(inf_fn, df, NULL, 2, 1e-12, 3, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Newton: nonfinite callback");
  datamunge_algorithms_NewtonRaphsonTrace_free(NULL);
  return check_finish();
}
