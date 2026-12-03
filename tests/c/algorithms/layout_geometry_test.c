/** @file layout_geometry_test.c
 *  @brief C tests for the layout geometry records (layout only). */
#include <datamunge/algorithms/layout_geometry.h>
#include <stddef.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_Circle2D c = {{1.0, 2.0}, 0.5};
  CHECK(c.center.x == 1.0 && c.center.y == 2.0 && c.radius == 0.5);
  CHECK(sizeof(datamunge_algorithms_Point2D) == 2 * sizeof(double));
  CHECK(offsetof(datamunge_algorithms_Point2D, y) == sizeof(double));
  CHECK(offsetof(datamunge_algorithms_Circle2D, radius) == sizeof(datamunge_algorithms_Point2D));
  return check_finish();
}
