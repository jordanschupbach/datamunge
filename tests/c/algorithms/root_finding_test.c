/** @file root_finding_test.c
 *  @brief C tests for datamunge/algorithms/root_finding.h. */
#include "../check.h"

#include <datamunge/algorithms/root_finding.h>

#include <math.h>

static datamunge_status cubic(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x * x * x - 2;
  return DATAMUNGE_OK;
}
static datamunge_status linear(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x - 0.25;
  return DATAMUNGE_OK;
}
static datamunge_status nan_after(void* ctx, double x, double* out) {
  int* calls = (int*)ctx;
  *out = ++*calls > 2 ? NAN : x;
  return DATAMUNGE_OK;
}
static datamunge_status failing(void* ctx, double x, double* out) {
  (void)ctx;
  (void)x;
  *out = 0;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

int main(void) {
  datamunge_algorithms_FalsePositionOptions o = datamunge_algorithms_FalsePositionOptions_default();
  CHECK(o.policy == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS && o.residual_tolerance == 1e-10 &&
        o.x_tolerance == 0 && o.max_iterations == 200);
  CHECK_STR(datamunge_algorithms_false_position_policy_name(DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN), "plain");
  CHECK_STR(datamunge_algorithms_false_position_policy_name((datamunge_algorithms_FalsePositionPolicy)9), "unknown");
  CHECK_STR(datamunge_algorithms_false_position_stop_name(DATAMUNGE_ALGORITHMS_FALSE_POSITION_EXACT_VALUE),
            "zero callback");
  CHECK_STR(datamunge_algorithms_false_position_stop_name(DATAMUNGE_ALGORITHMS_FALSE_POSITION_WEIGHT_UNDERFLOW),
            "weight underflow");

  datamunge_algorithms_RootResult r;
  CHECK_OK(datamunge_algorithms_false_position(cubic, NULL, 0, 2, 1e-12, 200, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.root, cbrt(2.0), 1e-9);
  CHECK(r.iterations > 0 && r.residual < 1e-12);
  CHECK_STATUS(datamunge_algorithms_false_position(cubic, NULL, 0, 2, 0, 200, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "false-position legacy tolerance must be positive finite");

  datamunge_algorithms_FalsePositionOutcome w;
  /* linear function: the first secant is exact */
  CHECK_OK(datamunge_algorithms_false_position_work(linear, NULL, -1, 1, NULL, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FALSE_POSITION_EXACT_VALUE && w.result.root == 0.25 && w.evaluations == 3);
  /* endpoint zero */
  CHECK_OK(datamunge_algorithms_false_position_work(linear, NULL, 0.25, 1, NULL, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ENDPOINT && w.result.converged && w.radius == 0);
  /* no bracket */
  CHECK_OK(datamunge_algorithms_false_position_work(linear, NULL, 1, 2, NULL, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FALSE_POSITION_NO_BRACKET && !w.result.converged && isinf(w.radius));
  /* plain policy never halves */
  o.policy = DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN;
  CHECK_OK(datamunge_algorithms_false_position_work(cubic, NULL, 0, 2, &o, &w));
  CHECK(w.weight_halvings == 0);
  o.policy = DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS;
  o.max_iterations = 3;
  o.residual_tolerance = 0;
  CHECK_OK(datamunge_algorithms_false_position_work(cubic, NULL, 0, 2, &o, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ITERATION_LIMIT && w.result.iterations == 3);

  datamunge_algorithms_FalsePositionTrace t;
  o = datamunge_algorithms_FalsePositionOptions_default();
  CHECK_OK(datamunge_algorithms_false_position_trace(cubic, NULL, 0, 2, &o, 0, &t));
  CHECK(t.evaluation_count == t.outcome.evaluations && t.step_count == (size_t)t.outcome.result.iterations);
  CHECK(t.captured_entries == t.evaluation_count + t.step_count);
  CHECK(t.evaluations[0].role == -1 && t.evaluations[1].role == 1 && t.evaluations[2].role == 0);
  CHECK(t.steps[t.step_count - 1].replaced == 0);
  const size_t entries = t.captured_entries;
  datamunge_algorithms_FalsePositionTrace_free(&t);
  CHECK(t.steps == NULL);
  datamunge_algorithms_FalsePositionTrace_free(NULL);
  CHECK_OK(datamunge_algorithms_false_position_trace(cubic, NULL, 0, 2, &o, entries, &t));
  datamunge_algorithms_FalsePositionTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_false_position_trace(cubic, NULL, 0, 2, &o, entries - 1, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "false-position capture exceeds whole-record limit");
  CHECK(t.evaluations == NULL);

  int calls = 0;
  CHECK_STATUS(datamunge_algorithms_false_position_work(nan_after, &calls, -1, 2, NULL, &w), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "false-position callback returned nonfinite value");
  CHECK_STATUS(datamunge_algorithms_false_position_work(failing, NULL, -1, 2, NULL, &w), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STATUS(datamunge_algorithms_false_position_work(NULL, NULL, -1, 2, NULL, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_false_position_work(linear, NULL, -INFINITY, 2, NULL, &w),
               DATAMUNGE_INVALID_ARGUMENT);
  o.max_iterations = 0;
  CHECK_STATUS(datamunge_algorithms_false_position_work(linear, NULL, -1, 2, &o, &w), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
