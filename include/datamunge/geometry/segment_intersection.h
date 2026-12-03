/** @file segment_intersection.h
 *  @brief Exact four-predicate segment contact classification with optional approximate
 *         crossing-point construction, and line intersection points.
 *
 *  Signs come from geometry/orientation.h (exact for finite binary64 inputs); a proper crossing
 *  point is built from the exact cross-difference ratio and a widened (long double) lerp.
 *
 *  C++: datamunge/geometry/segment_intersection.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_SEGMENT_INTERSECTION_H
#define DATAMUNGE_GEOMETRY_SEGMENT_INTERSECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Orientation of a triple (values match C++ Orientation). */
typedef enum datamunge_geometry_Orientation {
  DATAMUNGE_GEOMETRY_ORIENTATION_COLLINEAR = 0,        /**< Zero determinant. */
  DATAMUNGE_GEOMETRY_ORIENTATION_CLOCKWISE = 1,        /**< Negative determinant. */
  DATAMUNGE_GEOMETRY_ORIENTATION_COUNTERCLOCKWISE = 2  /**< Positive determinant. */
} datamunge_geometry_Orientation;

/** @brief Contact classification (values match C++ SegmentContact). */
typedef enum datamunge_geometry_SegmentContact {
  DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_NONE = 0,   /**< Empty intersection. */
  DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT = 1,  /**< Exactly one point. */
  DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_OVERLAP = 2 /**< Nonzero collinear overlap. */
} datamunge_geometry_SegmentContact;

/** @brief Classification record. */
typedef struct datamunge_geometry_SegmentIntersectionRun {
  datamunge_geometry_SegmentContact contact; /**< Contact classification. */
  int orientations[4];                       /**< Signs of p-q-r, p-q-s, r-s-p, r-s-q. */
  size_t orientation_tests;                  /**< Sign calls (four). */
  size_t bounding_tests;                     /**< Closed bounding-box checks. */
  datamunge_geometry_Point2D first;          /**< Point or lower overlap endpoint (zero otherwise). */
  datamunge_geometry_Point2D second;         /**< Same point or upper overlap endpoint. */
  int point_constructed;                     /**< Nonzero when first/second are populated. */
  long double parameter;                     /**< First-segment parameter of a constructed proper crossing. */
} datamunge_geometry_SegmentIntersectionRun;

/** @brief Orientation of (a, b, c).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("orientation: nonfinite coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_orientation(datamunge_geometry_Point2D a,
                                                                datamunge_geometry_Point2D b,
                                                                datamunge_geometry_Point2D c,
                                                                datamunge_geometry_Orientation* out);

/** @brief Classifies segments pq and rs.
 *  @param construct Nonzero to construct the approximate point of a proper crossing.
 *  @param out Receives the record.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("orientation: nonfinite coordinate");
 *          construction errors of datamunge_geometry_cross_difference_ratio(); DATAMUNGE_OVERFLOW
 *          ("line intersection: finite coordinate range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_segment_intersection_run(
    datamunge_geometry_Point2D p, datamunge_geometry_Point2D q, datamunge_geometry_Point2D r,
    datamunge_geometry_Point2D s, int construct, datamunge_geometry_SegmentIntersectionRun* out);

/** @brief Intersection of the infinite lines pq and rs.
 *  @param found Receives 0 for parallel (or degenerate) lines, else 1.
 *  @param out Receives the point when found (untouched otherwise).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cross_difference_sign: nonfinite coordinate");
 *          errors of datamunge_geometry_cross_difference_ratio(); DATAMUNGE_OVERFLOW
 *          ("line intersection: finite coordinate range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_line_intersection_point(datamunge_geometry_Point2D p,
                                                                            datamunge_geometry_Point2D q,
                                                                            datamunge_geometry_Point2D r,
                                                                            datamunge_geometry_Point2D s, int* found,
                                                                            datamunge_geometry_Point2D* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_SEGMENT_INTERSECTION_H */
