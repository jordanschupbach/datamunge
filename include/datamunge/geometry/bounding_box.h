/** @file bounding_box.h
 *  @brief Axis-aligned bounding box of a point set.
 *
 *  C++: datamunge/geometry/bounding_box.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_BOUNDING_BOX_H
#define DATAMUNGE_GEOMETRY_BOUNDING_BOX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Lower-left and upper-right corners. */
typedef struct datamunge_geometry_BoundingBox {
  datamunge_geometry_Point2D min; /**< Coordinate-wise minimum. */
  datamunge_geometry_Point2D max; /**< Coordinate-wise maximum. */
} datamunge_geometry_BoundingBox;

/** @brief The bounding box of @p points, starting from the first point and updating with
 *         strict comparisons (std::min/std::max semantics; NaN coordinates of later points are ignored).
 *  @param points The points.  @param n Their number.  @param out Receives the box.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("bounding_box: points must be non-empty"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_bounding_box(const datamunge_geometry_Point2D* points, size_t n,
                                                                 datamunge_geometry_BoundingBox* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_BOUNDING_BOX_H */
