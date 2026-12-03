/** @file polygon_test.c
 *  @brief C tests for polygon centroid and convexity. */
#include <datamunge/geometry/polygon.h>
#include "../check.h"

int main(void) {
  const datamunge_geometry_Point2D square[] = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
  datamunge_geometry_Point2D c = {0, 0};
  CHECK_OK(datamunge_geometry_polygon_centroid(square, 4, &c));
  CHECK_NEAR(c.x, 1.0, 1e-15);
  CHECK_NEAR(c.y, 1.0, 1e-15);
  const datamunge_geometry_Point2D tri[] = {{0, 0}, {3, 0}, {0, 3}};
  CHECK_OK(datamunge_geometry_polygon_centroid(tri, 3, &c));
  CHECK_NEAR(c.x, 1.0, 1e-15);
  CHECK_NEAR(c.y, 1.0, 1e-15);
  /* clockwise order gives the same centroid */
  const datamunge_geometry_Point2D cw[] = {{0, 0}, {0, 3}, {3, 0}};
  CHECK_OK(datamunge_geometry_polygon_centroid(cw, 3, &c));
  CHECK_NEAR(c.x, 1.0, 1e-15);
  const datamunge_geometry_Point2D line[] = {{0, 0}, {1, 1}, {2, 2}};
  CHECK_STATUS(datamunge_geometry_polygon_centroid(line, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polygon_centroid: polygon has zero area");
  CHECK_STATUS(datamunge_geometry_polygon_centroid(NULL, 0, &c), DATAMUNGE_INVALID_ARGUMENT);

  CHECK(datamunge_geometry_is_convex_polygon(square, 4));
  CHECK(datamunge_geometry_is_convex_polygon(cw, 3));
  CHECK(!datamunge_geometry_is_convex_polygon(square, 2));
  const datamunge_geometry_Point2D dart[] = {{0, 0}, {2, 1}, {4, 0}, {2, 3}};
  CHECK(!datamunge_geometry_is_convex_polygon(dart, 4));
  CHECK(datamunge_geometry_is_convex_polygon(line, 3)); /* all collinear: no turns either way */
  return check_finish();
}
