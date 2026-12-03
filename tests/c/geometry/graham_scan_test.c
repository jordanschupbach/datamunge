/** @file graham_scan_test.c
 *  @brief C tests for the exact-sign Graham scan. */
#include <datamunge/geometry/graham_scan.h>
#include <limits.h>
#include "../check.h"

int main(void) {
  const datamunge_geometry_Point2D pts[] = {{1, 1}, {0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 0}, {2, 2}};
  datamunge_geometry_GrahamTrace t;
  CHECK_OK(datamunge_geometry_graham_scan_run(pts, 7, NULL, 1, &t));
  CHECK(t.hull_count == 4);
  CHECK(t.hull[0].x == 0 && t.hull[0].y == 0 && t.input_indices[0] == 1);
  CHECK(t.hull[1].x == 2 && t.hull[1].y == 0);
  CHECK(t.hull[2].x == 2 && t.hull[2].y == 2 && t.input_indices[2] == 3);
  CHECK(t.hull[3].x == 0 && t.hull[3].y == 2);
  CHECK(t.work.input_points == 7 && t.work.distinct_points == 6 && t.work.duplicate_comparisons == 6);
  CHECK(t.work.pivot_comparisons == 5 && t.work.pushes == 6 && t.work.pops == 2);
  CHECK(t.ordered_count == 6 && t.ordered[0].input_index == 1);
  size_t pushes = 0;
  for (size_t i = 0; i < t.event_count; ++i) pushes += t.events[i].action == DATAMUNGE_GEOMETRY_HULL_PUSH;
  CHECK(pushes == 6 && t.events[t.event_count - 1].stack_size == 4);
  datamunge_geometry_GrahamTrace_free(&t);
  CHECK(t.hull == NULL && t.events == NULL);

  CHECK_OK(datamunge_geometry_graham_scan_run(pts, 2, NULL, 0, &t));
  CHECK(t.hull_count == 2 && t.hull[0].x == 0 && t.work.pushes == 0 && t.events == NULL);
  datamunge_geometry_GrahamTrace_free(&t);
  CHECK_OK(datamunge_geometry_graham_scan_run(NULL, 0, NULL, 1, &t));
  CHECK(t.hull_count == 0);
  datamunge_geometry_GrahamTrace_free(&t);

  datamunge_geometry_ConvexHullOptions o = {3, 0};
  CHECK_STATUS(datamunge_geometry_graham_scan_run(pts, 7, &o, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Graham point quota");
  o.max_points = 0;
  o.max_events = 5;
  CHECK_STATUS(datamunge_geometry_graham_scan_run(pts, 7, &o, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Graham event quota");
  CHECK_OK(datamunge_geometry_graham_scan_run(pts, 7, &o, 0, &t));
  datamunge_geometry_GrahamTrace_free(&t);
  const datamunge_geometry_Point2D bad[] = {{0, 0}, {INFINITY, 1}};
  CHECK_STATUS(datamunge_geometry_graham_scan_run(bad, 2, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Graham requires finite coordinates");

  long long counter = 10;
  CHECK_OK(datamunge_geometry_graham_scan_counted(pts, 7, &counter, &t));
  CHECK(counter == 10 + (long long)(t.work.angular_tests + t.work.sweep_tests));
  datamunge_geometry_GrahamTrace_free(&t);
  counter = LLONG_MAX;
  CHECK_STATUS(datamunge_geometry_graham_scan_counted(pts, 7, &counter, &t), DATAMUNGE_OVERFLOW);
  CHECK(counter == LLONG_MAX);
  CHECK_STR(datamunge_last_error(), "Graham accumulating counter overflow");
  return check_finish();
}
