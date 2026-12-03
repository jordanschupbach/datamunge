/* C tests for datamunge/algorithms/linear_interpolation.h. */
#include "../check.h"

#include <datamunge/algorithms/linear_interpolation.h>
#include <float.h>

int main(void) {
  const double xs[] = {0, 1, 3}, ys[] = {0, 10, 30};
  double v = 0;
  CHECK_OK(datamunge_algorithms_linear_interpolate(xs, 3, ys, 3, 2, &v));
  CHECK(v == 20);
  CHECK_OK(datamunge_algorithms_linear_interpolate(xs, 3, ys, 3, -1, &v));
  CHECK(v == -10);
  CHECK_OK(datamunge_algorithms_linear_interpolate(xs, 3, ys, 3, 4, &v));
  CHECK(v == 40);
  CHECK_STATUS(datamunge_algorithms_linear_interpolate(xs, 1, ys, 1, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "linear interpolation complete shape");
  const double bad[] = {0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_linear_interpolate(bad, 3, ys, 3, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "linear interpolation finite strictly ordered knots");
  CHECK_STATUS(datamunge_algorithms_linear_interpolate(xs, 3, ys, 3, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "linear interpolation finite query");

  datamunge_algorithms_LinearInterpolationEvaluation e;
  CHECK_OK(datamunge_algorithms_linear_interpolation_evaluate(xs, ys, 3, 1, &e));
  CHECK(e.exact_node && e.value == 10 && e.interval == 1 && e.fraction == 0);
  CHECK_OK(datamunge_algorithms_linear_interpolation_evaluate(xs, ys, 3, 0.5, &e));
  CHECK(!e.exact_node && e.interval == 0 && e.value == 5 && e.endpoint_tests == 2 && e.binary_tests >= 1);
  /* Overflowing ordinary arithmetic takes the widened path. */
  const double wx[] = {-DBL_MAX, DBL_MAX}, wy[] = {0, 1};
  CHECK_OK(datamunge_algorithms_linear_interpolation_evaluate(wx, wy, 2, 0, &e));
  CHECK(e.widened && e.value == 0.5);

  datamunge_algorithms_LinearInterpolationTrace t;
  CHECK_OK(datamunge_algorithms_linear_interpolation_trace(xs, ys, 3, 0.5, 0, &t));
  CHECK(t.knot_count == 3 && t.probe_count == 2 + t.evaluation.binary_tests);
  CHECK(t.probes[0].kind == 0 && !t.probes[0].predicate && t.probes[1].kind == 1);
  CHECK(t.captured_entries == 6 + t.probe_count);
  datamunge_algorithms_LinearInterpolationTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_linear_interpolation_trace(xs, ys, 3, 0.5, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "linear interpolation conservative capture quota");
  CHECK_OK(datamunge_algorithms_linear_interpolation_trace(xs, ys, 3, 0.5, 10, &t));
  datamunge_algorithms_LinearInterpolationTrace_free(&t);

  datamunge_algorithms_LinearInterpolationSineStudy s;
  CHECK_OK(datamunge_algorithms_linear_interpolation_sine_study(33, 1000, &s));
  CHECK(s.node_count == 33 && s.query_count == 1001);
  CHECK(s.max_grid_error <= s.error_reference * 1.0001 && s.max_grid_error > 0);
  datamunge_algorithms_LinearInterpolationSineStudy_free(&s);
  CHECK_STATUS(datamunge_algorithms_linear_interpolation_sine_study(1, 10, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "linear sine node/grid counts");
  return check_finish();
}
