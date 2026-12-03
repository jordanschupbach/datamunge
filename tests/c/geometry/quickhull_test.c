/** @file quickhull_test.c
 *  @brief C tests for datamunge/geometry/quickhull.h. */
#include "../check.h"

#include <datamunge/geometry/quickhull.h>

#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  const datamunge_geometry_Point2D pts[8] = {P(2, 2), P(0, 0), P(1, 1), P(2, 0), P(0, 2), P(0, 0), P(1, 0), P(1, 3)};
  datamunge_geometry_QuickhullResult r;
  CHECK_OK(datamunge_geometry_quickhull_run(pts, 8, NULL, 0, &r));
  CHECK(r.point_count == 7);
  CHECK(r.points[0].x == 0 && r.points[0].y == 0 && r.points[6].x == 2 && r.points[6].y == 2);
  CHECK(r.hull_count == 5);
  /* counterclockwise: every consecutive triple turns left */
  for (size_t i = 0; i < r.hull_count; ++i) {
    const datamunge_geometry_Point2D a = r.hull[i], b = r.hull[(i + 1) % r.hull_count],
                                     c = r.hull[(i + 2) % r.hull_count];
    CHECK(datamunge_geometry_cross(a, b, c) > 0);
  }
  CHECK(r.predicates == r.orientation_tests + r.area_comparisons);
  CHECK(r.steps == NULL);
  datamunge_geometry_QuickhullResult_free(&r);
  CHECK(r.hull == NULL);
  datamunge_geometry_QuickhullResult_free(NULL);

  CHECK_OK(datamunge_geometry_quickhull_run(pts, 8, NULL, 1, &r));
  CHECK(r.step_count >= 1);
  CHECK(r.steps[0].a == 0 && r.steps[0].b == 6);
  datamunge_geometry_QuickhullResult_free(&r);

  /* fewer than three distinct points: the sorted table */
  const datamunge_geometry_Point2D two[3] = {P(1, 0), P(0, 0), P(1, 0)};
  CHECK_OK(datamunge_geometry_quickhull_run(two, 3, NULL, 0, &r));
  CHECK(r.hull_count == 2 && r.hull[0].x == 0 && r.hull[1].x == 1 && r.predicates == 0);
  datamunge_geometry_QuickhullResult_free(&r);
  CHECK_OK(datamunge_geometry_quickhull_run(two, 0, NULL, 0, &r));
  CHECK(r.hull_count == 0);
  /* collinear */
  const datamunge_geometry_Point2D line[4] = {P(0, 0), P(1, 1), P(2, 2), P(3, 3)};
  CHECK_OK(datamunge_geometry_quickhull_run(line, 4, NULL, 0, &r));
  CHECK(r.hull_count == 2);
  datamunge_geometry_QuickhullResult_free(&r);

  datamunge_geometry_QuickhullOptions o = datamunge_geometry_QuickhullOptions_default();
  CHECK(o.max_points == 1000000 && o.max_predicates == 10000000 && o.max_trace_entries == 1000000);
  o.max_points = 7;
  CHECK_STATUS(datamunge_geometry_quickhull_run(pts, 8, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickhull: input policy");
  o.max_points = 0;
  o.max_predicates = 3;
  CHECK_STATUS(datamunge_geometry_quickhull_run(pts, 8, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickhull: predicate policy");
  CHECK(r.hull == NULL && r.points == NULL);
  o.max_predicates = 0;
  o.max_trace_entries = 2;
  CHECK_STATUS(datamunge_geometry_quickhull_run(pts, 8, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quickhull: history policy");
  const datamunge_geometry_Point2D bad[2] = {P(0, 0), P(0, INFINITY)};
  CHECK_STATUS(datamunge_geometry_quickhull_run(bad, 2, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quickhull: nonfinite coordinate");
  return check_finish();
}
