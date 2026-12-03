/* C tests for datamunge/algorithms/ternary_search.h */
#include <datamunge/algorithms/ternary_search.h>
#include <float.h>
#include <math.h>

#include "../check.h"

static datamunge_status parabola(double x, double* v, void* user) {
  double c = *(const double*)user;
  *v = -(x - c) * (x - c);
  return DATAMUNGE_OK;
}

static datamunge_status vee(double x, double* v, void* user) {
  (void)user;
  *v = -fabs(x);
  return DATAMUNGE_OK;
}

static datamunge_status bad(double x, double* v, void* user) {
  (void)user;
  *v = x > 0 ? NAN : x;
  return DATAMUNGE_OK;
}

static datamunge_status failing(double x, double* v, void* user) {
  (void)x;
  (void)v;
  (void)user;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

int main(void) {
  double c = 2.5;
  datamunge_algorithms_TernaryRun r;
  CHECK_OK(datamunge_algorithms_ternary_search_max_run(parabola, &c, 0, 10, NULL, &r));
  CHECK(fabs(r.result.x - 2.5) < 1e-8 && r.converged && !r.precision_limited);
  CHECK(r.evaluations == (size_t)(2 * r.result.iterations + 1) && r.steps == NULL);
  datamunge_algorithms_TernaryRun_free(&r);

  datamunge_algorithms_TernaryOptions o = datamunge_algorithms_TernaryOptions_default();
  CHECK(o.tolerance == 1e-9 && o.max_iterations == 200);
  o.max_iterations = 3;
  CHECK_OK(datamunge_algorithms_ternary_search_min_trace(parabola, &c, 0, 9, &o, &r));
  CHECK(r.result.iterations == 3 && r.step_count == 3 && !r.converged);
  CHECK(r.steps[0].first == 3 && r.steps[0].second == 6 && !r.steps[0].kept_left); /* min of -(x-c)^2 is at an end */
  CHECK(r.steps[2].lo_after == r.lo && r.steps[2].hi_after == r.hi);
  datamunge_algorithms_TernaryRun_free(&r);
  datamunge_algorithms_TernaryRun_free(NULL);

  /* Full-range bracket: the width overflows, so thirds are interpolated. */
  o = datamunge_algorithms_TernaryOptions_default();
  o.max_iterations = 1;
  CHECK_OK(datamunge_algorithms_ternary_search_max_trace(vee, NULL, -DBL_MAX, DBL_MAX, &o, &r));
  CHECK(r.step_count == 1 && isfinite(r.steps[0].first) && r.steps[0].first < 0 && r.steps[0].second > 0);
  datamunge_algorithms_TernaryRun_free(&r);

  /* Adjacent doubles: no strict reduction is representable. */
  o.tolerance = 0;
  o.max_iterations = 10;
  CHECK_OK(datamunge_algorithms_ternary_search_max_run(parabola, &c, 1.0, nextafter(1.0, 2.0), &o, &r));
  CHECK(r.precision_limited && r.result.iterations == 0 && r.evaluations == 1);
  datamunge_algorithms_TernaryRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_ternary_search_max_run(NULL, NULL, 0, 1, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ternary controls");
  CHECK_STATUS(datamunge_algorithms_ternary_search_max_run(parabola, &c, 1, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_ternary_search_max_run(bad, NULL, -1, 1, NULL, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "ternary finite objective");
  CHECK_STATUS(datamunge_algorithms_ternary_search_min_run(failing, NULL, -1, 1, NULL, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  o = datamunge_algorithms_TernaryOptions_default();
  o.max_records = 2;
  CHECK_STATUS(datamunge_algorithms_ternary_search_min_trace(parabola, &c, 0, 9, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ternary history");
  return check_finish();
}
