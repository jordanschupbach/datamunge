/** @file ridders_test.c
 *  @brief C tests for datamunge/algorithms/ridders.h. */
#include "../check.h"

#include <datamunge/algorithms/ridders.h>

static datamunge_status quadratic(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x * x - 2.0;
  return DATAMUNGE_OK;
}
static datamunge_status positive(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x * x + 1.0;
  return DATAMUNGE_OK;
}
static datamunge_status nan_fn(void* ctx, double x, double* out) {
  (void)ctx;
  (void)x;
  *out = NAN;
  return DATAMUNGE_OK;
}
static datamunge_status failing(void* ctx, double x, double* out) {
  (void)x;
  (void)out;
  ++*(int*)ctx;
  return datamunge_error(DATAMUNGE_IO_ERROR, "user failure");
}

int main(void) {
  datamunge_algorithms_RootResult r;
  CHECK_OK(datamunge_algorithms_ridders(quadratic, NULL, 0.0, 2.0, 1e-12, 100, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.root, sqrt(2.0), 1e-12);
  CHECK(r.iterations >= 1 && r.iterations < 10);
  CHECK(r.residual <= 1e-12);

  datamunge_algorithms_RiddersRun run;
  CHECK_OK(datamunge_algorithms_ridders_run(quadratic, NULL, 2.0, 0.0, NULL, 1, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL || run.stop == DATAMUNGE_ALGORITHMS_RIDDERS_INTERVAL);
  CHECK(run.bracketed && run.result.converged);
  CHECK(run.evaluation_count == run.function_evaluations);
  CHECK(run.evaluations[0].x == 0.0 && run.evaluations[0].value == -2.0);
  CHECK(run.evaluations[1].x == 2.0 && run.evaluations[1].value == 2.0);
  CHECK(run.step_count == (size_t)run.result.iterations);
  CHECK(run.steps[0].a == 0.0 && run.steps[0].b == 2.0 && run.steps[0].midpoint == 1.0);
  CHECK(run.steps[0].midpoint_value == -1.0);
  CHECK(run.steps[0].normalized_radicand > 0);
  CHECK(run.lower <= sqrt(2.0) && sqrt(2.0) <= run.upper);
  datamunge_algorithms_RiddersRun_free(&run);
  CHECK(run.steps == NULL && run.evaluations == NULL);
  datamunge_algorithms_RiddersRun_free(NULL);

  CHECK_OK(datamunge_algorithms_ridders_run(positive, NULL, -1.0, 1.0, NULL, 0, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_RIDDERS_NO_BRACKET && !run.bracketed && !run.result.converged);
  CHECK(run.result.residual == 2.0 && run.result.root == -1.0);
  CHECK(run.function_evaluations == 2);

  CHECK_OK(datamunge_algorithms_ridders(quadratic, NULL, 0.0, 2.0, 1e-12, 0, &r));
  CHECK(!r.converged && r.iterations == 0);

  datamunge_algorithms_RiddersOptions o = datamunge_algorithms_RiddersOptions_default();
  CHECK(o.max_iterations == 100 && o.max_evaluations == 1000000);
  o.max_evaluations = 2;
  CHECK_STATUS(datamunge_algorithms_ridders_run(quadratic, NULL, 0.0, 2.0, &o, 0, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ridders: callback policy");
  o = datamunge_algorithms_RiddersOptions_default();
  o.max_trace_entries = 2;
  CHECK_STATUS(datamunge_algorithms_ridders_run(quadratic, NULL, 0.0, 2.0, &o, 1, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ridders: history policy");
  CHECK(run.evaluations == NULL);
  CHECK_STATUS(datamunge_algorithms_ridders_run(NULL, NULL, 0.0, 2.0, NULL, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ridders: callback/endpoints/controls");
  CHECK_STATUS(datamunge_algorithms_ridders_run(quadratic, NULL, 0.0, INFINITY, NULL, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_ridders_run(nan_fn, NULL, 0.0, 1.0, NULL, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ridders: nonfinite callback");
  CHECK_STATUS(datamunge_algorithms_ridders(quadratic, NULL, 0.0, 2.0, 1e-10, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ridders: negative budget");
  int calls = 0;
  CHECK_STATUS(datamunge_algorithms_ridders(failing, &calls, 0.0, 2.0, 1e-10, 10, &r), DATAMUNGE_IO_ERROR);
  CHECK(calls == 1);
  return check_finish();
}
