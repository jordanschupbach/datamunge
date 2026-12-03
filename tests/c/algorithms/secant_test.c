/** @file secant_test.c
 *  @brief C tests for datamunge/algorithms/secant.h. */
#include "../check.h"

#include <datamunge/algorithms/secant.h>

static datamunge_status linear(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x - 1.0;
  return DATAMUNGE_OK;
}
static datamunge_status quadratic(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x * x - 2.0;
  return DATAMUNGE_OK;
}
static datamunge_status constant(void* ctx, double x, double* out) {
  (void)ctx;
  (void)x;
  *out = 3.0;
  return DATAMUNGE_OK;
}
static datamunge_status inf_fn(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x > 0 ? INFINITY : -1.0;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_SecantRun run;
  CHECK_OK(datamunge_algorithms_secant_run(linear, NULL, 0.0, 3.0, NULL, 1, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL && run.result.converged);
  CHECK(run.result.root == 1.0 && run.result.residual == 0.0 && run.result.iterations == 1);
  CHECK(run.proposals == 1 && run.function_evaluations == 3);
  CHECK(run.evaluation_count == 3 && run.evaluations[2].x == 1.0);
  CHECK(run.step_count == 1 && run.steps[0].evaluated && (double)run.steps[0].proposal == 1.0);
  CHECK(run.steps[0].previous == 0.0 && run.steps[0].current == 3.0);
  datamunge_algorithms_SecantRun_free(&run);
  CHECK(run.steps == NULL);
  datamunge_algorithms_SecantRun_free(NULL);

  datamunge_algorithms_RootResult r;
  CHECK_OK(datamunge_algorithms_secant(quadratic, NULL, 1.0, 2.0, 1e-12, 100, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.root, sqrt(2.0), 1e-12);

  CHECK_OK(datamunge_algorithms_secant_run(constant, NULL, 0.0, 1.0, NULL, 1, &run));
  CHECK(run.stop == DATAMUNGE_ALGORITHMS_SECANT_HORIZONTAL && !run.result.converged);
  CHECK(run.step_count == 1 && !run.steps[0].evaluated && (double)run.steps[0].proposal == 1.0);
  datamunge_algorithms_SecantRun_free(&run);

  CHECK_OK(datamunge_algorithms_secant(linear, NULL, 1.0, 5.0, 1e-10, 100, &r));
  CHECK(r.converged && r.root == 1.0 && r.iterations == 0);
  CHECK_OK(datamunge_algorithms_secant(quadratic, NULL, 1.0, 2.0, 1e-12, 0, &r));
  CHECK(!r.converged && r.root == 2.0 && r.residual == 2.0);

  datamunge_algorithms_SecantOptions o = datamunge_algorithms_SecantOptions_default();
  CHECK(o.max_iterations == 100 && o.tolerance == 1e-10);
  o.max_evaluations = 3;
  CHECK_STATUS(datamunge_algorithms_secant_run(quadratic, NULL, 1.0, 2.0, &o, 0, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "secant: callback policy");
  o = datamunge_algorithms_SecantOptions_default();
  o.max_trace_entries = 3;
  CHECK_STATUS(datamunge_algorithms_secant_run(quadratic, NULL, 1.0, 2.0, &o, 1, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "secant: capture policy");
  CHECK_STATUS(datamunge_algorithms_secant_run(NULL, NULL, 1.0, 2.0, NULL, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "secant: callback/points/controls");
  o = datamunge_algorithms_SecantOptions_default();
  o.tolerance = -1;
  CHECK_STATUS(datamunge_algorithms_secant_run(linear, NULL, 1.0, 2.0, &o, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_secant_run(inf_fn, NULL, -1.0, 2.0, NULL, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "secant: nonfinite callback");
  CHECK_STATUS(datamunge_algorithms_secant(linear, NULL, 0.0, 2.0, 1e-10, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "secant: negative attempt budget");
  return check_finish();
}
