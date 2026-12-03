/* C tests for algorithms/halley.h. */
#include <datamunge/algorithms/halley.h>
#include <limits.h>
#include <math.h>

#include "../check.h"

static datamunge_status f(void* c, double x, double* o) { (void)c; *o = x * x - 2; return DATAMUNGE_OK; }
static datamunge_status df(void* c, double x, double* o) { (void)c; *o = 2 * x; return DATAMUNGE_OK; }
static datamunge_status d2f(void* c, double x, double* o) { (void)c; (void)x; *o = 2; return DATAMUNGE_OK; }
static datamunge_status zero(void* c, double x, double* o) { (void)c; (void)x; *o = 0; return DATAMUNGE_OK; }
static datamunge_status nan_fn(void* c, double x, double* o) { (void)c; (void)x; *o = NAN; return DATAMUNGE_OK; }

int main(void) {
  datamunge_algorithms_HalleyRun r;
  CHECK_OK(datamunge_algorithms_halley_run(f, df, d2f, NULL, 1, 1e-12, 100, &r));
  CHECK(r.result.converged && r.stop == DATAMUNGE_ALGORITHMS_HALLEY_RESIDUAL);
  CHECK_NEAR(r.result.root, sqrt(2.0), 1e-12);
  CHECK(r.work.f_calls == r.work.updates + 1 && r.work.df_calls == r.work.updates);
  CHECK(r.work.updates <= 5);

  CHECK_OK(datamunge_algorithms_halley_run(f, zero, zero, NULL, 1, 1e-12, 100, &r));
  CHECK(!r.result.converged && r.stop == DATAMUNGE_ALGORITHMS_HALLEY_ZERO_DENOMINATOR && r.result.iterations == 1);

  CHECK_OK(datamunge_algorithms_halley_run(f, df, d2f, NULL, 1, 1e-12, 0, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_HALLEY_ITERATION_LIMIT && r.result.iterations == 0 && r.work.f_calls == 1);
  CHECK(r.result.residual == 1);

  datamunge_algorithms_HalleyTrace t;
  CHECK_OK(datamunge_algorithms_halley_trace(f, df, d2f, NULL, 1, 1e-12, 100, 0, &t));
  CHECK(t.step_count == t.run.work.f_calls && t.steps[0].inspection == 1 && t.steps[0].x == 1);
  CHECK(t.steps[0].denominator == 2.0 * 2 * 2 - (-1.0) * 2 && t.steps[0].updated);
  CHECK(t.steps[0].next == 1 - 2.0 * -1 * 2 / 10);
  CHECK(!t.steps[t.step_count - 1].updated);
  datamunge_algorithms_HalleyTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_halley_trace(f, df, d2f, NULL, 1, 1e-12, 100, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Halley online capture limit");

  CHECK_STATUS(datamunge_algorithms_halley_run(NULL, df, d2f, NULL, 1, 1e-12, 100, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Halley controls/callbacks invalid");
  CHECK_STATUS(datamunge_algorithms_halley_run(f, df, d2f, NULL, 1, 1e-12, INT_MAX, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_halley_run(f, df, d2f, NULL, 1, -1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_halley_run(nan_fn, df, d2f, NULL, 1, 1e-12, 1, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Halley callback is nonfinite");
  datamunge_algorithms_HalleyTrace_free(NULL);
  return check_finish();
}
