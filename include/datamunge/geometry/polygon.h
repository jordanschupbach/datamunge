/** @file polygon.h
 *  @brief Area centroid and convexity test of a simple polygon.
 *
 *  C++: datamunge/geometry/polygon.hpp wraps this API (polygon_centroid, is_convex_polygon).
 */
#ifndef DATAMUNGE_GEOMETRY_POLYGON_H
#define DATAMUNGE_GEOMETRY_POLYGON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Centroid of the polygon's enclosed area (uniform density).
 *  @param vertices Vertices in order.  @param n Their number.  @param out Receives the centroid.
 *  @return DATAMUNGE_INVALID_ARGUMENT "polygon_centroid: polygon has zero area" for a degenerate
 *          polygon; statuses of datamunge_geometry_shoelace_run() (default options). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_polygon_centroid(const datamunge_geometry_Point2D* vertices,
                                                                     size_t n, datamunge_geometry_Point2D* out);

/** @brief Whether every consecutive vertex triple turns the same way (collinear triples allowed).
 *  @param vertices Vertices in order.  @param n Their number.
 *  @return Nonzero for a convex polygon; zero below three vertices. */
DATAMUNGE_C_API int datamunge_geometry_is_convex_polygon(const datamunge_geometry_Point2D* vertices, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_POLYGON_H */
