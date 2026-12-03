/** @file bounding_box_test.c
 *  @brief C tests for datamunge/geometry/bounding_box.h. */
#include "../check.h"

#include <datamunge/geometry/bounding_box.h>

int main(void) {
  const datamunge_geometry_Point2D p[4] = {{1, 5}, {-2, 3}, {4, -1}, {0, 0}};
  datamunge_geometry_BoundingBox b;
  CHECK_OK(datamunge_geometry_bounding_box(p, 4, &b));
  CHECK(b.min.x == -2 && b.min.y == -1 && b.max.x == 4 && b.max.y == 5);
  CHECK_OK(datamunge_geometry_bounding_box(p, 1, &b));
  CHECK(b.min.x == 1 && b.max.y == 5);
  const datamunge_geometry_Point2D n[2] = {{1, 1}, {NAN, 2}};
  CHECK_OK(datamunge_geometry_bounding_box(n, 2, &b));
  CHECK(b.min.x == 1 && b.max.x == 1 && b.max.y == 2);
  CHECK_STATUS(datamunge_geometry_bounding_box(p, 0, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounding_box: points must be non-empty");
  return check_finish();
}
