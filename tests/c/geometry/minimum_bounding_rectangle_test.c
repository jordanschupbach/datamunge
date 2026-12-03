/** @file minimum_bounding_rectangle_test.c
 *  @brief C tests for the minimum-area bounding rectangle. */
#include <datamunge/geometry/minimum_bounding_rectangle.h>
#include "../check.h"

int main(void) {
  datamunge_geometry_Point2D demo[4];
  CHECK_OK(datamunge_geometry_bounding_rectangle_demo(6, 2, 0.523598775598298873, demo));
  CHECK(demo[0].x == 0 && demo[0].y == 0);
  CHECK_NEAR(demo[1].x, 6 * cos(0.523598775598298873), 1e-15);
  datamunge_geometry_MinimumBoundingRectangle r;
  CHECK_OK(datamunge_geometry_minimum_bounding_rectangle(demo, 4, &r));
  CHECK_NEAR(r.area, 12.0, 1e-12);
  CHECK_NEAR(r.width * r.height, r.area, 0);
  CHECK((fabs(r.width - 6) < 1e-12 && fabs(r.height - 2) < 1e-12) || (fabs(r.width - 2) < 1e-12 && fabs(r.height - 6) < 1e-12));
  CHECK_STATUS(datamunge_geometry_bounding_rectangle_demo(0, 2, 0, demo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounding_rectangle_demo: positive finite dimensions and angle required");

  const datamunge_geometry_Point2D tri[] = {{0, 0}, {4, 0}, {0, 3}, {1, 1}};
  datamunge_geometry_MinimumBoundingRectangleTrace t;
  CHECK_OK(datamunge_geometry_minimum_bounding_rectangle_trace(tri, 4, 0, &t));
  CHECK(t.input_count == 4 && t.hull_count == 3 && t.candidate_count == 3 && t.projections == 9);
  CHECK(t.captured_entries == 4 + 3 + 3 + 4);
  CHECK(t.candidates[0].selected);
  CHECK_NEAR(t.result.area, 12.0, 1e-12); /* the right angle's legs give 4 x 3 */
  datamunge_geometry_MinimumBoundingRectangleTrace_free(&t);
  CHECK(t.input == NULL);
  CHECK_STATUS(datamunge_geometry_minimum_bounding_rectangle_trace(tri, 4, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "bounding rectangle: capture quota exceeded");

  const datamunge_geometry_Point2D line[] = {{0, 0}, {1, 1}, {2, 2}};
  CHECK_STATUS(datamunge_geometry_minimum_bounding_rectangle(line, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounding rectangle: nondegenerate hull required");
  const datamunge_geometry_Point2D bad[] = {{0, NAN}};
  CHECK_STATUS(datamunge_geometry_minimum_bounding_rectangle(bad, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounding rectangle: finite points required");
  const datamunge_geometry_Point2D huge[] = {{-1e308, -1e308}, {1e308, -1e308}, {0, 1e308}};
  CHECK_STATUS(datamunge_geometry_minimum_bounding_rectangle(huge, 3, &r), DATAMUNGE_OVERFLOW);
  return check_finish();
}
