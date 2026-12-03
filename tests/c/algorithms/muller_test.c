/* C tests for algorithms/muller.h. */
#include <datamunge/algorithms/muller.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

static datamunge_status f(void* c, double x, double* o) { (void)c; *o = x * x - 2; return DATAMUNGE_OK; }
static datamunge_status lin(void* c, double x, double* o) { (void)c; *o = x - 1; return DATAMUNGE_OK; }
static datamunge_status pos(void* c, double x, double* o) { (void)c; *o = x * x + 1; return DATAMUNGE_OK; }

int main(void) {
  CHECK_STR(datamunge_algorithms_muller_stop_name(DATAMUNGE_ALGORITHMS_MULLER_COINCIDENT_NODES), "coincident-nodes");
  CHECK_STR(datamunge_algorithms_muller_stop_name((datamunge_algorithms_MullerStop)7), "unknown");
  datamunge_algorithms_MullerRun r;
  CHECK_OK(datamunge_algorithms_muller_run(f, NULL, 0, 1, 2, 1e-12, 100, &r));
  CHECK(r.result.converged && r.stop == DATAMUNGE_ALGORITHMS_MULLER_RESIDUAL);
  CHECK_NEAR(r.result.root, sqrt(2.0), 1e-12);
  CHECK(r.evaluations == 3 + r.updates);
  /* the quadratic is exact: one update lands on the root */
  CHECK(r.updates == 1);
  CHECK_OK(datamunge_algorithms_muller_run(f, NULL, 0, 0, 2, 1e-12, 100, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_MULLER_COINCIDENT_NODES && !r.result.converged);
  CHECK_OK(datamunge_algorithms_muller_run(pos, NULL, -1, 0.5, 2, 1e-12, 5, &r));
  CHECK(r.clamped_discriminants > 0);
  CHECK_OK(datamunge_algorithms_muller_run(lin, NULL, 3, 4, 5, 1e-12, 0, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT && r.inspections == 1 && r.evaluations == 3);

  datamunge_algorithms_MullerTrace t;
  CHECK_OK(datamunge_algorithms_muller_trace(f, NULL, 0, 1, 2, 1e-12, 100, 0, &t));
  CHECK(t.initial[0] == 0 && t.initial[2] == 2 && t.max_iterations == 100);
  CHECK(t.evaluation_count == 4 && t.evaluations[0].initial && !t.evaluations[3].initial);
  CHECK(t.step_count == 2 && t.steps[0].updated && t.steps[0].quadratic && t.steps[0].a == 1);
  CHECK(t.captured_entries == 5 + 4 + 2);
  datamunge_algorithms_MullerTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_muller_trace(f, NULL, 0, 1, 2, 1e-12, 100, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "muller: capture quota exceeded");

  CHECK_STATUS(datamunge_algorithms_muller_run(NULL, NULL, 0, 1, 2, 1e-12, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "muller: invalid callable or controls");
  CHECK_STATUS(datamunge_algorithms_muller_run(f, NULL, 0, NAN, 2, 1e-12, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "muller: finite seeds required");
  CHECK_STATUS(datamunge_algorithms_muller_run(lin, NULL, -1e308, 1e308, 0, 1e-12, 1, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "muller: nonfinite produced arithmetic");
  CHECK_STATUS(datamunge_algorithms_muller_run(f, NULL, 0, 1, 2, 1e-12, INT_MAX, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_muller_run(f, NULL, 1e308, 1, 2, 1e-12, 1, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "muller: nonfinite callback result");
  datamunge_algorithms_MullerTrace_free(NULL);
  return check_finish();
}
