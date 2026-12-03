/** @file polygon_clip_test.c
 *  @brief C tests for Sutherland-Hodgman clipping. */
#include <datamunge/geometry/polygon_clip.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

static double area(const datamunge_geometry_Point2D* p, size_t n) {
  double s = 0;
  for (size_t i = 0, j = n - 1; i < n; j = i++) s += p[j].x * p[i].y - p[i].x * p[j].y;
  return s / 2;
}

int main(void) {
  const datamunge_geometry_Point2D a[] = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
  const datamunge_geometry_Point2D b[] = {{1, 1}, {3, 1}, {3, 3}, {1, 3}};
  datamunge_geometry_Point2D* out = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_geometry_clip_polygon(a, 4, b, 4, &out, &n));
  CHECK(n == 4);
  CHECK_NEAR(area(out, n), 1.0, 1e-12);
  datamunge_free(out);

  const datamunge_geometry_Point2D far[] = {{10, 10}, {11, 10}, {11, 11}, {10, 11}};
  CHECK_OK(datamunge_geometry_clip_polygon(a, 4, far, 4, &out, &n));
  CHECK(n == 0 && out == NULL);

  CHECK_OK(datamunge_geometry_clip_polygon(a, 4, NULL, 0, &out, &n));
  CHECK(n == 4 && out[2].x == 2 && out[2].y == 2);
  datamunge_free(out);

  const datamunge_geometry_Point2D tri[] = {{-1, -1}, {5, -1}, {-1, 5}};
  CHECK_OK(datamunge_geometry_clip_polygon(tri, 3, a, 4, &out, &n));
  CHECK_NEAR(area(out, n), 4.0, 1e-12);
  datamunge_free(out);

  CHECK(datamunge_geometry_inside_clip_edge((datamunge_geometry_Point2D){0, 1}, a[0], a[1]));
  CHECK(!datamunge_geometry_inside_clip_edge((datamunge_geometry_Point2D){0, -1}, a[0], a[1]));
  return check_finish();
}
