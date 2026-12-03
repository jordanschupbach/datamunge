/** @file polygon.c
 *  @brief Polygon centroid and convexity (C port of polygon.hpp).
 */
#include <datamunge/geometry/polygon.h>
#include <datamunge/geometry/shoelace.h>

datamunge_status datamunge_geometry_polygon_centroid(const datamunge_geometry_Point2D* vertices, size_t n,
                                                     datamunge_geometry_Point2D* out) {
  datamunge_geometry_ShoelaceRun run = {0};
  DATAMUNGE_TRY(datamunge_geometry_shoelace_run(vertices, n, NULL, 0, &run));
  datamunge_geometry_ShoelaceRun_free(&run);
  const double area = run.signed_area;
  if (area == 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polygon_centroid: polygon has zero area");
  double cx = 0.0, cy = 0.0;
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const double cross_term = vertices[j].x * vertices[i].y - vertices[i].x * vertices[j].y;
    cx += (vertices[j].x + vertices[i].x) * cross_term;
    cy += (vertices[j].y + vertices[i].y) * cross_term;
  }
  const double factor = 1.0 / (6.0 * area);
  out->x = cx * factor;
  out->y = cy * factor;
  return DATAMUNGE_OK;
}

int datamunge_geometry_is_convex_polygon(const datamunge_geometry_Point2D* vertices, size_t n) {
  if (n < 3) return 0;
  int saw_positive = 0, saw_negative = 0;
  for (size_t i = 0; i < n; ++i) {
    const double turn = datamunge_geometry_cross(vertices[i], vertices[(i + 1) % n], vertices[(i + 2) % n]);
    if (turn > 0.0) saw_positive = 1;
    if (turn < 0.0) saw_negative = 1;
    if (saw_positive && saw_negative) return 0;
  }
  return 1;
}
