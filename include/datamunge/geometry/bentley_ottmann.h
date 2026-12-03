/** @file bentley_ottmann.h
 *  @brief Bentley-Ottmann sweep for proper segment crossings, a brute-force reference and
 *         parallel-coordinate segment construction.
 *
 *  The sweep status is a sorted array ordered by height at the sweep line (tolerance
 *  1e-12 * (1 + |hi| + |hj|), then slope, then index); crossings through a common point are
 *  handled as one block. Events are ordered by (x, type, y), ties by segment indices.
 *
 *  C++: datamunge/geometry/bentley_ottmann.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_BENTLEY_OTTMANN_H
#define DATAMUNGE_GEOMETRY_BENTLEY_OTTMANN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A line segment. */
typedef struct datamunge_geometry_Segment {
  datamunge_geometry_Point2D a; /**< One end point. */
  datamunge_geometry_Point2D b; /**< The other end point. */
} datamunge_geometry_Segment;

/** @brief One proper crossing. */
typedef struct datamunge_geometry_SegmentIntersection {
  datamunge_geometry_Point2D point; /**< Crossing point. */
  int first;                        /**< Smaller segment index. */
  int second;                       /**< Larger segment index. */
} datamunge_geometry_SegmentIntersection;

/** @brief Sweep output. Release with datamunge_geometry_SweepResult_free(). */
typedef struct datamunge_geometry_SweepResult {
  datamunge_geometry_SegmentIntersection* intersections; /**< Crossings in sweep order. */
  size_t intersection_count;                             /**< Number of crossings. */
  size_t events;                                         /**< Processed events. */
  size_t intersection_tests;                             /**< Pair tests. */
  size_t max_status;                                     /**< Largest status size. */
} datamunge_geometry_SweepResult;

/** @brief Whether AB and CD cross properly (strictly opposite orientations on both sides).
 *  @param out Receives A + t (B - A) with t = d1 / (d1 - d2) when they do (unchanged otherwise). */
DATAMUNGE_C_API bool datamunge_geometry_proper_intersection(datamunge_geometry_Point2D A, datamunge_geometry_Point2D B,
                                                            datamunge_geometry_Point2D C, datamunge_geometry_Point2D D,
                                                            datamunge_geometry_Point2D* out);

/** @brief Reports every proper crossing of @p segments with the Bentley-Ottmann sweep.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY (@p out zeroed on failure). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_bentley_ottmann_sweep(const datamunge_geometry_Segment* segments,
                                                                          size_t n,
                                                                          datamunge_geometry_SweepResult* out);

/** @brief Releases the crossings of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_SweepResult_free(datamunge_geometry_SweepResult* result);

/** @brief Every proper crossing by testing all pairs (i < j, in order).
 *  @param out Receives the crossings (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_segment_intersections_brute(
    const datamunge_geometry_Segment* segments, size_t n, datamunge_geometry_SegmentIntersection** out,
    size_t* count);

/** @brief Segments (0, u_i + i * tie_break) to (1, v_i + i * tie_break) with u, v rescaled to [0, 1]
 *         (0.5 for a constant axis).
 *  @param out Receives n segments (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("parallel_coordinate_segments: lengths differ");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_parallel_coordinate_segments(const double* left, size_t left_count,
                                                                                 const double* right,
                                                                                 size_t right_count, double tie_break,
                                                                                 datamunge_geometry_Segment** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_BENTLEY_OTTMANN_H */
