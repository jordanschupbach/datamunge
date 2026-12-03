/** @file point_in_polygon_test.c
 *  @brief C tests for datamunge/geometry/point_in_polygon.h. */
#include "../check.h"

#include <datamunge/geometry/point_in_polygon.h>

#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  const datamunge_geometry_Point2D sq[4] = {P(0, 0), P(2, 0), P(2, 2), P(0, 2)};
  datamunge_geometry_PolygonRayTrace t;
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(1, 1), sq, 4, 0, 0, &t));
  CHECK(t.inside == 1 && t.location == DATAMUNGE_GEOMETRY_POLYGON_INSIDE && t.edges == NULL);
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(3, 1), sq, 4, 0, 0, &t));
  CHECK(t.inside == 0 && t.location == DATAMUNGE_GEOMETRY_POLYGON_OUTSIDE);
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(0, 1), sq, 4, 0, 0, &t));
  CHECK(t.location == DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY);
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(2, 2), sq, 4, 0, 0, &t));
  CHECK(t.location == DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY);
  /* empty path is outside; singleton boundary is its point */
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(0, 0), sq, 0, 1, 0, &t));
  CHECK(t.location == DATAMUNGE_GEOMETRY_POLYGON_OUTSIDE && t.edge_count == 0);
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(2, 0), sq + 1, 1, 0, 0, &t));
  CHECK(t.location == DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY);
  /* trace */
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(1, 1), sq, 4, 1, 0, &t));
  CHECK(t.edge_count == 4);
  CHECK(t.edges[0].previous == 3 && t.edges[0].current == 0);
  CHECK(t.edges[3].inside_after == t.inside);
  int toggles = 0;
  for (size_t i = 0; i < t.edge_count; ++i) toggles += t.edges[i].toggled;
  CHECK(toggles == 1);
  datamunge_geometry_PolygonRayTrace_free(&t);
  CHECK(t.edges == NULL);
  datamunge_geometry_PolygonRayTrace_free(NULL);
  CHECK_STATUS(datamunge_geometry_point_in_polygon_run(P(1, 1), sq, 4, 1, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polygon ray history cap");
  CHECK_STATUS(datamunge_geometry_point_in_polygon_run(P(NAN, 1), sq, 4, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "point in polygon requires finite coordinates");
  const datamunge_geometry_Point2D bad[3] = {P(0, 0), P(INFINITY, 0), P(0, 1)};
  CHECK_STATUS(datamunge_geometry_point_in_polygon_run(P(0, 0), bad, 3, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  /* huge coordinates: exact predicates, no overflow */
  const datamunge_geometry_Point2D big[3] = {P(-1e308, -1e308), P(1e308, -1e308), P(0, 1e308)};
  CHECK_OK(datamunge_geometry_point_in_polygon_run(P(0, 0), big, 3, 0, 0, &t));
  CHECK(t.location == DATAMUNGE_GEOMETRY_POLYGON_INSIDE);
  return check_finish();
}
