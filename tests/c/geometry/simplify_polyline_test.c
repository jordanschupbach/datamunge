/** @file simplify_polyline_test.c
 *  @brief C tests for datamunge/geometry/simplify_polyline.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/simplify_polyline.h>

int main(void) {
  const datamunge_geometry_Point2D a = {0, 0}, b = {4, 0}, p = {1, 3};
  CHECK(datamunge_geometry_point_to_line_distance(p, a, b) == 3.0);
  CHECK(datamunge_geometry_point_to_line_distance((datamunge_geometry_Point2D){3, 4}, a, a) == 5.0);

  const datamunge_geometry_Point2D line[5] = {{0, 0}, {1, 0.1}, {2, -0.1}, {3, 5}, {4, 0}};
  datamunge_geometry_Point2D* out = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_geometry_simplify_polyline(line, 5, 1.0, &out, &n));
  CHECK(n == 4);
  CHECK(out[0].x == 0 && out[1].x == 2 && out[2].x == 3 && out[3].x == 4);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_simplify_polyline(line, 5, 10.0, &out, &n));
  CHECK(n == 2 && out[0].x == 0 && out[1].x == 4);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_simplify_polyline(line, 5, 0.0, &out, &n));
  CHECK(n == 5);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_simplify_polyline(line, 2, 0.0, &out, &n));
  CHECK(n == 2 && out[1].y == 0.1);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_simplify_polyline(line, 0, 0.0, &out, &n));
  CHECK(n == 0 && out == NULL);
  /* Negative epsilon keeps collinear points (the C++ original recursed without end). */
  const datamunge_geometry_Point2D col[4] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}};
  CHECK_OK(datamunge_geometry_simplify_polyline(col, 4, -1.0, &out, &n));
  CHECK(n == 4);
  datamunge_free(out);
  CHECK_OK(datamunge_geometry_simplify_polyline(col, 4, 0.0, &out, &n));
  CHECK(n == 2);
  datamunge_free(out);
  return check_finish();
}
