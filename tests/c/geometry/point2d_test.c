/** @file point2d_test.c
 *  @brief C tests for datamunge/geometry/point2d.h. */
#include <datamunge/geometry/point2d.h>

#include "../check.h"

int main(void) {
  const datamunge_geometry_Point2D o = {0, 0}, p = {3, 4}, e1 = {1, 0}, e2 = {0, 1};
  CHECK(datamunge_geometry_squared_distance(o, p) == 25.0);
  CHECK(datamunge_geometry_distance(o, p) == 5.0);
  CHECK(datamunge_geometry_cross(o, e1, e2) == 1.0);
  CHECK(datamunge_geometry_cross(o, e2, e1) == -1.0);
  CHECK(datamunge_geometry_cross(o, e1, e1) == 0.0);
  const datamunge_geometry_Point2D nz = {-0.0, 1}, pz = {0.0, 1}, n = {NAN, 1};
  CHECK(datamunge_geometry_Point2D_equal(nz, pz));
  CHECK(!datamunge_geometry_Point2D_equal(n, n));
  const datamunge_geometry_Point2D big = {1e200, 0};
  CHECK(isinf(datamunge_geometry_distance(o, big))); /* unchecked: the square overflows */
  return check_finish();
}
