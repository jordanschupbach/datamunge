/** @file simplify_polyline.h
 *  @brief Douglas-Peucker polyline simplification.
 *
 *  C++: datamunge/geometry/simplify_polyline.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_SIMPLIFY_POLYLINE_H
#define DATAMUNGE_GEOMETRY_SIMPLIFY_POLYLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distance from @p p to the line through @p a and @p b (to @p a when they coincide). */
DATAMUNGE_C_API double datamunge_geometry_point_to_line_distance(datamunge_geometry_Point2D p,
                                                                 datamunge_geometry_Point2D a,
                                                                 datamunge_geometry_Point2D b);

/** @brief Simplifies a polyline: keeps the farthest point from the baseline while that distance
 *         exceeds @p epsilon, recursively; fewer than three points are returned unchanged and a
 *         negative @p epsilon keeps every point.
 *  @param points The polyline.  @param n Its length.  @param epsilon Tolerance.
 *  @param out Receives the kept points in order (release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_simplify_polyline(const datamunge_geometry_Point2D* points,
                                                                      size_t n, double epsilon,
                                                                      datamunge_geometry_Point2D** out,
                                                                      size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_SIMPLIFY_POLYLINE_H */
