/** @file bounding_box.c
 *  @brief Axis-aligned bounding box. */
#include <datamunge/geometry/bounding_box.h>

datamunge_status datamunge_geometry_bounding_box(const datamunge_geometry_Point2D* points, size_t n,
                                                 datamunge_geometry_BoundingBox* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bounding_box: points must be non-empty");
  datamunge_geometry_BoundingBox bb;
  bb.min = points[0];
  bb.max = points[0];
  for (size_t i = 0; i < n; ++i) {
    const datamunge_geometry_Point2D p = points[i];
    if (p.x < bb.min.x) bb.min.x = p.x;
    if (p.y < bb.min.y) bb.min.y = p.y;
    if (bb.max.x < p.x) bb.max.x = p.x;
    if (bb.max.y < p.y) bb.max.y = p.y;
  }
  *out = bb;
  return DATAMUNGE_OK;
}
