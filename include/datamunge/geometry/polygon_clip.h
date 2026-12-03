/** @file polygon_clip.h
 *  @brief Sutherland-Hodgman clipping of a polygon against a convex counterclockwise polygon.
 *
 *  C++: datamunge/geometry/polygon_clip.hpp wraps this API (clip_polygon).
 */
#ifndef DATAMUNGE_GEOMETRY_POLYGON_CLIP_H
#define DATAMUNGE_GEOMETRY_POLYGON_CLIP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Whether @p p lies on or left of the directed edge a -> b (cross(a, b, p) >= 0).
 *  @param p Point.  @param a Edge start.  @param b Edge end.  @return Nonzero when inside. */
DATAMUNGE_C_INLINE int datamunge_geometry_inside_clip_edge(datamunge_geometry_Point2D p, datamunge_geometry_Point2D a,
                                                           datamunge_geometry_Point2D b) {
  return datamunge_geometry_cross(a, b, p) >= 0.0;
}

/** @brief Clips @p subject against the convex counterclockwise polygon @p clip.
 *
 *  A clockwise or non-convex clip polygon gives a wrong (possibly empty) result, not an error.
 *  @param subject Subject vertices.  @param subject_n Their number.
 *  @param clip Clip vertices.  @param clip_n Their number.
 *  @param out Receives the clipped polygon, allocated with datamunge_alloc (release with
 *         datamunge_free; NULL when empty).
 *  @param out_n Receives its vertex count.
 *  @return DATAMUNGE_NO_MEMORY; statuses of datamunge_geometry_line_intersection_point(). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_clip_polygon(const datamunge_geometry_Point2D* subject,
                                                                 size_t subject_n,
                                                                 const datamunge_geometry_Point2D* clip, size_t clip_n,
                                                                 datamunge_geometry_Point2D** out, size_t* out_n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_POLYGON_CLIP_H */
