/** @file rotating_calipers_test.c
 *  @brief C tests for geometry/rotating_calipers.h: diameter, events, caps and the fixture cloud. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/rotating_calipers.h>
#include <float.h>
#include <math.h>

int main(void) {
  const datamunge_geometry_Point2D   rect[5] = {{0, 0}, {4, 0}, {4, 3}, {0, 3}, {1, 1}};
  const datamunge_geometry_Point2D   two[3]  = {{1, 1}, {1, 1}, {4, 5}};
  const datamunge_geometry_Point2D   huge[2] = {{-DBL_MAX, -DBL_MAX}, {DBL_MAX, DBL_MAX}};
  const datamunge_geometry_Point2D   bad[2]  = {{0, 0}, {INFINITY, 0}};
  datamunge_geometry_DiameterOptions o       = datamunge_geometry_DiameterOptions_default();
  datamunge_geometry_DiameterRun     r;
  datamunge_geometry_Point2D*        cloud = NULL;
  datamunge_geometry_Point2D*        again = NULL;
  size_t                             i, pairs = 0;

  CHECK(o.max_points == 1000000 && o.max_events == 10000000 && o.max_trace_entries == 1000000);
  CHECK_OK(datamunge_geometry_polygon_diameter_run(rect, 5, NULL, 1, &r));
  CHECK(r.hull_count == 4);
  CHECK(r.result.distance == 5.0);
  CHECK(r.event_count == r.area_tests + r.pair_tests && r.event_count > 0);
  for (i = 0; i < r.event_count; ++i) pairs += r.events[i].kind == DATAMUNGE_GEOMETRY_CALIPER_PAIR_TEST;
  CHECK(pairs == r.pair_tests);
  datamunge_geometry_DiameterRun_free(&r);
  CHECK(r.hull == NULL);

  CHECK_OK(datamunge_geometry_polygon_diameter_run(two, 3, NULL, 0, &r));
  CHECK(r.hull_count == 2 && r.pair_tests == 1 && r.area_tests == 0 && r.event_count == 0);
  CHECK(r.result.distance == 5.0);
  datamunge_geometry_DiameterRun_free(&r);

  CHECK_STATUS(datamunge_geometry_polygon_diameter_run(two, 2, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diameter: need two distinct points");
  CHECK_STATUS(datamunge_geometry_polygon_diameter_run(bad, 2, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diameter: nonfinite point");
  CHECK_STATUS(datamunge_geometry_polygon_diameter_run(huge, 2, NULL, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "diameter: distance range");
  o.max_points = 4;
  CHECK_STATUS(datamunge_geometry_polygon_diameter_run(rect, 5, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "diameter: source policy");
  o.max_points = 0;
  o.max_events = 3;
  CHECK_STATUS(datamunge_geometry_polygon_diameter_run(rect, 5, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "diameter: event policy");
  CHECK(r.hull == NULL);

  CHECK_OK(datamunge_geometry_diameter_example_cloud(31337, &cloud));
  CHECK_OK(datamunge_geometry_diameter_example_cloud(31337, &again));
  for (i = 0; i < 50; ++i) CHECK(cloud[i].x == again[i].x && cloud[i].y == again[i].y && isfinite(cloud[i].x));
  CHECK_OK(datamunge_geometry_polygon_diameter_run(cloud, 50, NULL, 0, &r));
  CHECK(r.result.distance > 0.0 && r.hull_count >= 3);
  datamunge_geometry_DiameterRun_free(&r);
  datamunge_free(cloud);
  datamunge_free(again);
  return check_finish();
}
