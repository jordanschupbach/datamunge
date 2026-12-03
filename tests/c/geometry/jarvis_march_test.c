/** @file jarvis_march_test.c
 *  @brief C tests for the exact-sign Jarvis march. */
#include <datamunge/geometry/jarvis_march.h>
#include <limits.h>
#include "../check.h"

int main(void) {
  const datamunge_geometry_Point2D pts[] = {{1, 1}, {0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 0}, {2, 2}};
  datamunge_geometry_JarvisTrace t;
  CHECK_OK(datamunge_geometry_jarvis_march_run(pts, 7, NULL, 1, &t));
  CHECK(t.hull_count == 4);
  /* starts at the lexicographically smallest point and turns clockwise-first rejection */
  CHECK(t.hull[0].x == 0 && t.hull[0].y == 0 && t.input_indices[0] == 1);
  CHECK(t.work.input_points == 7 && t.work.distinct_points == 6 && t.work.duplicate_comparisons == 6);
  CHECK(t.work.wrap_steps == 4 && t.sorted_count == 6);
  CHECK(t.events[0].action == DATAMUNGE_GEOMETRY_JARVIS_START);
  CHECK(t.events[t.event_count - 1].action == DATAMUNGE_GEOMETRY_JARVIS_SELECT && t.events[t.event_count - 1].after == 0);
  size_t tests = 0;
  for (size_t i = 0; i < t.event_count; ++i) tests += t.events[i].action == DATAMUNGE_GEOMETRY_JARVIS_TEST;
  CHECK(tests == t.work.orientation_tests && tests == 4 * 4);
  int has[4] = {0, 0, 0, 0};
  for (size_t i = 0; i < 4; ++i) {
    const datamunge_geometry_Point2D p = t.hull[i];
    if (p.x == 0 && p.y == 0) has[0] = 1;
    if (p.x == 2 && p.y == 0) has[1] = 1;
    if (p.x == 2 && p.y == 2) has[2] = 1;
    if (p.x == 0 && p.y == 2) has[3] = 1;
  }
  CHECK(has[0] && has[1] && has[2] && has[3]);
  datamunge_geometry_JarvisTrace_free(&t);
  CHECK(t.hull == NULL);

  CHECK_OK(datamunge_geometry_jarvis_march_run(pts, 1, NULL, 0, &t));
  CHECK(t.hull_count == 1 && t.work.wrap_steps == 0);
  datamunge_geometry_JarvisTrace_free(&t);

  datamunge_geometry_ConvexHullOptions o = {6, 0};
  CHECK_STATUS(datamunge_geometry_jarvis_march_run(pts, 7, &o, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Jarvis complete point cap");
  o.max_points = 0;
  o.max_events = 3;
  CHECK_STATUS(datamunge_geometry_jarvis_march_run(pts, 7, &o, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Jarvis event cap");
  const datamunge_geometry_Point2D bad[] = {{NAN, 0}};
  CHECK_STATUS(datamunge_geometry_jarvis_march_run(bad, 1, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Jarvis finite points required");

  long long counter = -5;
  CHECK_OK(datamunge_geometry_jarvis_march_counted(pts, 7, &counter, &t));
  CHECK(counter == -5 + 16);
  datamunge_geometry_JarvisTrace_free(&t);
  counter = LLONG_MAX - 1;
  CHECK_STATUS(datamunge_geometry_jarvis_march_counted(pts, 7, &counter, &t), DATAMUNGE_OVERFLOW);
  CHECK(counter == LLONG_MAX - 1);
  return check_finish();
}
