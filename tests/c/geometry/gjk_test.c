/** @file gjk_test.c
 *  @brief C tests for datamunge/geometry/gjk.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/gjk.h>

int main(void) {
  const datamunge_geometry_Point2D a[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  const datamunge_geometry_Point2D b[4] = {{3, 0}, {4, 0}, {4, 1}, {3, 1}};
  datamunge_geometry_GjkRun r;
  CHECK_OK(datamunge_geometry_gjk_distance_run(a, 4, b, 4, 100, &r));
  CHECK_NEAR(r.distance, 2.0, 1e-12);
  CHECK(r.stop == DATAMUNGE_GEOMETRY_GJK_STOP_PROGRESS_TOLERANCE);
  CHECK(r.work.support_calls == 2 * (r.work.progress_checks + 1));

  const datamunge_geometry_Point2D c[3] = {{0.5, 0.5}, {2, 0.5}, {0.5, 2}};
  CHECK_OK(datamunge_geometry_gjk_distance_run(a, 4, c, 3, 100, &r));
  CHECK(r.distance == 0.0);
  CHECK(r.stop == DATAMUNGE_GEOMETRY_GJK_STOP_TRIANGLE_CONTAINS_ORIGIN ||
        r.stop == DATAMUNGE_GEOMETRY_GJK_STOP_NEAR_ORIGIN);

  CHECK_OK(datamunge_geometry_gjk_distance_run(a, 0, b, 4, 100, &r));
  CHECK(r.stop == DATAMUNGE_GEOMETRY_GJK_STOP_EMPTY_INPUT && r.distance == 0 && r.simplex_size == 0);
  CHECK_OK(datamunge_geometry_gjk_distance_run(a, 4, b, 4, 0, &r));
  CHECK(r.stop == DATAMUNGE_GEOMETRY_GJK_STOP_ITERATION_LIMIT && r.work.iterations == 0);

  datamunge_geometry_GjkTrace t;
  CHECK_OK(datamunge_geometry_gjk_distance_trace(a, 4, b, 4, 100, 0, &t));
  CHECK(t.event_count >= 3);
  CHECK(t.events[0].kind == DATAMUNGE_GEOMETRY_GJK_EVENT_INITIAL);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_GEOMETRY_GJK_EVENT_PROGRESS);
  CHECK(t.events[t.event_count - 1].value == t.run.distance);
  datamunge_geometry_GjkTrace_free(&t);
  CHECK(t.events == NULL);
  datamunge_geometry_GjkTrace_free(NULL);
  CHECK_STATUS(datamunge_geometry_gjk_distance_trace(a, 4, b, 4, 100, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "GJK: complete record quota/capacity exceeded");

  const datamunge_geometry_Point2D bad[1] = {{NAN, 0}};
  CHECK_STATUS(datamunge_geometry_gjk_distance_run(a, 4, bad, 1, 100, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GJK: finite coordinates required");
  const datamunge_geometry_Point2D huge[1] = {{1e300, 1e300}};
  CHECK_STATUS(datamunge_geometry_gjk_distance_run(huge, 1, a, 4, 100, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "GJK: nonfinite arithmetic intermediate");

  CHECK_STR(datamunge_geometry_gjk_stop_name(DATAMUNGE_GEOMETRY_GJK_STOP_NEAR_ORIGIN), "near_origin");
  CHECK_STR(datamunge_geometry_gjk_stop_name((datamunge_geometry_GjkStopReason)99), "unknown");

  datamunge_geometry_Point2D* p = NULL;
  CHECK_OK(datamunge_geometry_regular_polygon((datamunge_geometry_Point2D){1, 2}, 2.0, 4, 0.0, 0, &p));
  CHECK(p[0].x == 3.0 && p[0].y == 2.0);
  CHECK_NEAR(p[1].y, 4.0, 1e-15);
  datamunge_free(p);
  CHECK_STATUS(datamunge_geometry_regular_polygon((datamunge_geometry_Point2D){0, 0}, -1.0, 4, 0.0, 0, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_regular_polygon((datamunge_geometry_Point2D){0, 0}, 1.0, 5, 0.0, 4, &p),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "regular_polygon: whole vertex count exceeds quota/capacity");
  return check_finish();
}
