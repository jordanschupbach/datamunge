/* C tests for datamunge/algorithms/midpoint_circle.h. */
#include "../check.h"

#include <datamunge/algorithms/midpoint_circle.h>
#include <limits.h>

int main(void) {
  CHECK(datamunge_algorithms_midpoint_circle_demo_radius() == 12);
  datamunge_algorithms_MidpointCircleAnalysis a;
  CHECK_OK(datamunge_algorithms_midpoint_circle_analyze(0, 0, 0, &a));
  CHECK(a.point_count == 8 && a.iterations == 1);
  CHECK(a.points[0].first == 0 && a.points[7].second == 0);
  datamunge_algorithms_MidpointCircleAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_midpoint_circle_analyze(5, 5, -1, &a));
  CHECK(a.point_count == 0 && a.iterations == 0);
  datamunge_algorithms_MidpointCircleAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_midpoint_circle_analyze(1, 2, 10, &a));
  CHECK(a.point_count == 8 * a.iterations && a.iterations == a.east_steps + a.southeast_steps);
  CHECK(a.points[0].first == 11 && a.points[0].second == 2);
  datamunge_algorithms_MidpointCircleAnalysis_free(&a);
  CHECK_STATUS(datamunge_algorithms_midpoint_circle_analyze(INT_MAX, 0, 1, &a), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "midpoint circle coordinate range");

  datamunge_algorithms_MidpointCircleTrace t;
  CHECK_OK(datamunge_algorithms_midpoint_circle_trace(0, 0, 3, 0, &t));
  CHECK(t.radius == 3 && t.step_count == t.analysis.iterations && t.captured_entries == 3 + 9 * t.step_count);
  CHECK(t.steps[0].x == 3 && t.steps[0].y == 0 && t.steps[0].d == -2 && t.steps[0].east);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MidpointCircleTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_midpoint_circle_trace(0, 0, 3, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "midpoint circle complete capture");
  CHECK_STATUS(datamunge_algorithms_midpoint_circle_trace(0, 0, 3, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "midpoint circle capture inputs");

  datamunge_algorithms_MidpointCircleStudy s;
  CHECK_OK(datamunge_algorithms_midpoint_circle_study(0, 0, 0, &s));
  CHECK(s.unique_count == 1 && s.duplicate_emissions == 7 && s.maximum_radial_error == 0.0);
  datamunge_algorithms_MidpointCircleStudy_free(&s);
  CHECK_OK(datamunge_algorithms_midpoint_circle_study(0, 0, 5, &s));
  int sorted = 1;
  for (size_t i = 1; i < s.unique_count; ++i)
    sorted &= s.unique_points[i - 1].first < s.unique_points[i].first ||
              (s.unique_points[i - 1].first == s.unique_points[i].first &&
               s.unique_points[i - 1].second < s.unique_points[i].second);
  CHECK(sorted);
  CHECK(s.maximum_radial_error < 0.5 && s.unique_count + s.duplicate_emissions == s.analysis.point_count);
  datamunge_algorithms_MidpointCircleStudy_free(&s);
  return check_finish();
}
