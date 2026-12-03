/** @file golden_section_search_test.c
 *  @brief C tests for datamunge/algorithms/golden_section_search.h. */
#include <datamunge/algorithms/golden_section_search.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_status parabola(void* ctx, double x, double* out) {
  const double m = *(const double*)ctx;
  *out = -(x - m) * (x - m);
  return DATAMUNGE_OK;
}

static datamunge_status nan_objective(void* ctx, double x, double* out) {
  (void)ctx;
  *out = x > 0.5 ? NAN : x;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* ctx, double x, double* out) {
  (void)ctx;
  (void)x;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

int main(void) {
  double m = 1.25;
  datamunge_algorithms_GoldenRun r;
  CHECK_OK(datamunge_algorithms_golden_section_run(parabola, &m, -3, 4, 1e-9, 500, &r));
  CHECK(fabs(r.result.argmax - 1.25) < 1e-8 && r.stop == DATAMUNGE_ALGORITHMS_GOLDEN_WIDTH);
  CHECK(r.evaluations == (size_t)r.result.iterations + 3 && r.final_state.b - r.final_state.a <= 1e-9);
  CHECK_OK(datamunge_algorithms_golden_section_run(parabola, &m, -3, 4, 1e-9, 5, &r));
  CHECK(r.result.iterations == 5 && r.stop == DATAMUNGE_ALGORITHMS_GOLDEN_ITERATION_LIMIT);
  CHECK_OK(datamunge_algorithms_golden_section_run(parabola, &m, 2, 2, 0, 0, &r));
  CHECK(r.result.argmax == 2 && r.evaluations == 3);
  CHECK_STATUS(datamunge_algorithms_golden_section_run(parabola, &m, 4, -3, 1e-9, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_golden_section_run(parabola, &m, -1.7e308, 1.7e308, 0, 5, &r), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_algorithms_golden_section_run(nan_objective, NULL, 0, 1, 1e-9, 50, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "golden_section_search: nonfinite objective");
  CHECK_STATUS(datamunge_algorithms_golden_section_run(failing, NULL, 0, 1, 1e-9, 50, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");

  datamunge_algorithms_GoldenTrace t;
  CHECK_OK(datamunge_algorithms_golden_section_trace(parabola, &m, -3, 4, 1e-3, 500, 0, &t));
  CHECK(t.event_count == (size_t)t.run.result.iterations + 2);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_GOLDEN_INITIAL && t.events[0].evaluations == 2);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_GOLDEN_STOP &&
        t.events[t.event_count - 1].evaluated_x == t.run.result.argmax);
  CHECK(t.events[1].after.a == t.events[2].before.a);
  datamunge_algorithms_GoldenTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_golden_section_trace(parabola, &m, -3, 4, 1e-3, 500, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "golden_section_trace: complete record limit");
  CHECK(strcmp(datamunge_algorithms_golden_stop_name(DATAMUNGE_ALGORITHMS_GOLDEN_WIDTH), "width") == 0);
  return check_finish();
}
