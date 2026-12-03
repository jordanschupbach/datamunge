/** @file point2d.h
 *  @brief Planar points and the unchecked double-valued vector primitives.
 *
 *  Header-only (static inline): squared distance, distance and the cross determinant perform no
 *  validation; overflow, underflow and NaN follow ordinary double arithmetic.
 *
 *  C++: datamunge/geometry/point2d.hpp wraps this API (datamunge::geometry::Point2D and friends).
 */
#ifndef DATAMUNGE_GEOMETRY_POINT2D_H
#define DATAMUNGE_GEOMETRY_POINT2D_H

#include <datamunge/base/export.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief A point or free vector with double coordinates. */
typedef struct datamunge_geometry_Point2D {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} datamunge_geometry_Point2D;

/** @brief Coordinate-wise double equality (signed zeros equal, NaN unequal).
 *  @return 1 or 0. */
DATAMUNGE_C_INLINE int datamunge_geometry_Point2D_equal(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  return a.x == b.x && a.y == b.y;
}

/** @brief Squared Euclidean distance (dx*dx + dy*dy, unchecked). */
DATAMUNGE_C_INLINE double datamunge_geometry_squared_distance(datamunge_geometry_Point2D a,
                                                              datamunge_geometry_Point2D b) {
  const double dx = a.x - b.x, dy = a.y - b.y;
  return dx * dx + dy * dy;
}

/** @brief sqrt of datamunge_geometry_squared_distance() (no hypot; may overflow). */
DATAMUNGE_C_INLINE double datamunge_geometry_distance(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  return sqrt(datamunge_geometry_squared_distance(a, b));
}

/** @brief The double determinant (b - a) x (c - a); its sign is not certified. */
DATAMUNGE_C_INLINE double datamunge_geometry_cross(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                   datamunge_geometry_Point2D c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_POINT2D_H */
