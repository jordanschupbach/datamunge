/** @file minimum_bounding_rectangle.h
 *  @brief Minimum-area enclosing rectangle by scanning every convex-hull edge direction, with
 *         optional per-edge candidate capture, and a rotated-rectangle demo generator.
 *
 *  C++: datamunge/geometry/minimum_bounding_rectangle.hpp wraps this API
 *  (minimum_bounding_rectangle, minimum_bounding_rectangle_trace, bounding_rectangle_demo).
 *
 *  Reference: H. Freeman and R. Shapira (1975), Determining the minimum-area encasing rectangle
 *  for an arbitrary closed curve, Communications of the ACM 18(7), 409-413.
 */
#ifndef DATAMUNGE_GEOMETRY_MINIMUM_BOUNDING_RECTANGLE_H
#define DATAMUNGE_GEOMETRY_MINIMUM_BOUNDING_RECTANGLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The selected rectangle. */
typedef struct datamunge_geometry_MinimumBoundingRectangle {
  datamunge_geometry_Point2D corners[4]; /**< Adjacent corners. */
  double width;                          /**< Extent along the chosen hull edge. */
  double height;                         /**< Extent along its perpendicular. */
  double area;                           /**< width * height. */
} datamunge_geometry_MinimumBoundingRectangle;

/** @brief One hull-edge orientation tested. */
typedef struct datamunge_geometry_BoundingRectangleCandidate {
  size_t edge;                          /**< Hull-edge index. */
  datamunge_geometry_Point2D direction; /**< Unit outgoing edge. */
  double min_u;                         /**< Minimum parallel projection. */
  double max_u;                         /**< Maximum parallel projection. */
  double min_v;                         /**< Minimum perpendicular projection. */
  double max_v;                         /**< Maximum perpendicular projection. */
  double area;                          /**< Candidate area. */
  bool selected;                        /**< Strict improvement at this edge. */
} datamunge_geometry_BoundingRectangleCandidate;

/** @brief Input, hull, candidates and result. Release with
 *  datamunge_geometry_MinimumBoundingRectangleTrace_free(). */
typedef struct datamunge_geometry_MinimumBoundingRectangleTrace {
  datamunge_geometry_Point2D* input;                        /**< Copy of the input. */
  size_t input_count;                                       /**< Its size. */
  datamunge_geometry_Point2D* hull;                         /**< Counterclockwise hull. */
  size_t hull_count;                                        /**< Its size. */
  datamunge_geometry_BoundingRectangleCandidate* candidates; /**< One per hull edge. */
  size_t candidate_count;                                   /**< Their number. */
  datamunge_geometry_MinimumBoundingRectangle result;       /**< First strictly smallest rectangle. */
  size_t projections;                                       /**< Projected hull points (h^2). */
  size_t captured_entries;                                  /**< Admitted capture units. */
} datamunge_geometry_MinimumBoundingRectangleTrace;

/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_geometry_MinimumBoundingRectangleTrace_free(
    datamunge_geometry_MinimumBoundingRectangleTrace* t);

/** @brief Minimum-area rectangle enclosing @p points.
 *  @param points Points.  @param n Their number.  @param out Receives the rectangle.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("bounding rectangle: finite points required",
 *          "bounding rectangle: nondegenerate hull required"); DATAMUNGE_OVERFLOW ("bounding
 *          rectangle: edge geometry overflow", "... projection overflow", "... area overflow",
 *          "... corner overflow"); statuses of datamunge_geometry_convex_hull_run(). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_minimum_bounding_rectangle(
    const datamunge_geometry_Point2D* points, size_t n, datamunge_geometry_MinimumBoundingRectangle* out);

/** @brief The same scan, keeping the input, hull and every candidate.
 *  @param points Points.  @param n Their number.
 *  @param max_entries Capture quota in entries (zero disables; C++ default 1000000).
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_geometry_minimum_bounding_rectangle(), plus DATAMUNGE_LENGTH_ERROR
 *          ("bounding rectangle: capture quota exceeded", "bounding rectangle: work count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_minimum_bounding_rectangle_trace(
    const datamunge_geometry_Point2D* points, size_t n, size_t max_entries,
    datamunge_geometry_MinimumBoundingRectangleTrace* out);

/** @brief Corners of a width x height rectangle at the origin rotated by @p radians.
 *  @param width Positive width (C++ default 6).  @param height Positive height (default 2).
 *  @param radians Angle (default pi / 6).  @param out Receives four corners.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("bounding_rectangle_demo: positive finite dimensions and
 *          angle required"); DATAMUNGE_OVERFLOW ("bounding_rectangle_demo: coordinate overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_bounding_rectangle_demo(double width, double height,
                                                                            double radians,
                                                                            datamunge_geometry_Point2D out[4]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_MINIMUM_BOUNDING_RECTANGLE_H */
