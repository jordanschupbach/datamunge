/** @file quickhull.h
 *  @brief Iterative planar Quickhull with exact orientation predicates and optional candidate
 *         histories.
 *
 *  Points are sorted lexicographically (stable merge sort) and deduplicated, split by the
 *  extreme baseline, and each subproblem keeps the first candidate of greatest exact signed
 *  area (geometry/orientation.h).
 *
 *  C++: datamunge/geometry/quickhull.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_QUICKHULL_H
#define DATAMUNGE_GEOMETRY_QUICKHULL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Policies; zero disables a bound. */
typedef struct datamunge_geometry_QuickhullOptions {
  size_t max_points;        /**< Input vertex cap (C++ default 1000000). */
  size_t max_predicates;    /**< Orientation plus area-comparison cap (C++ default 10000000). */
  size_t max_trace_entries; /**< Retained indices plus step headers (C++ default 1000000). */
} datamunge_geometry_QuickhullOptions;

/** @brief One nonempty directed-baseline subproblem (indices into the sorted point table). */
typedef struct datamunge_geometry_QuickhullStep {
  size_t a;                /**< Baseline start. */
  size_t b;                /**< Baseline end. */
  size_t farthest;         /**< First point with greatest exact signed area. */
  size_t* candidates;      /**< Strict-left candidates. */
  size_t candidate_count;  /**< Their number. */
  size_t* left;            /**< Strict-left child of a -> farthest. */
  size_t left_count;       /**< Its size. */
  size_t* right;           /**< Strict-left child of farthest -> b. */
  size_t right_count;      /**< Its size. */
} datamunge_geometry_QuickhullStep;

/** @brief Hull, sorted point table, work and optional steps. Release with
 *  datamunge_geometry_QuickhullResult_free(). */
typedef struct datamunge_geometry_QuickhullResult {
  datamunge_geometry_Point2D* hull;        /**< Counterclockwise strict hull. */
  size_t hull_count;                       /**< Hull size. */
  datamunge_geometry_Point2D* points;      /**< Sorted unique input table. */
  size_t point_count;                      /**< Table size. */
  datamunge_geometry_QuickhullStep* steps; /**< Preorder steps (capture only). */
  size_t step_count;                       /**< Number of steps. */
  size_t orientation_tests;                /**< Orientation predicates, including the winding check. */
  size_t area_comparisons;                 /**< Farthest-point area comparisons. */
  size_t predicates;                       /**< Sum of the two. */
} datamunge_geometry_QuickhullResult;

/** @brief Returns the default policies. */
DATAMUNGE_C_API datamunge_geometry_QuickhullOptions datamunge_geometry_QuickhullOptions_default(void);

/** @brief Runs Quickhull.
 *  @param points Input.  @param n Its size.  @param options Policies (NULL for defaults).
 *  @param capture Nonzero to keep steps.  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("quickhull: input policy", "quickhull: predicate
 *          policy", "quickhull: history policy"); DATAMUNGE_INVALID_ARGUMENT ("quickhull: nonfinite
 *          coordinate"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_quickhull_run(const datamunge_geometry_Point2D* points, size_t n,
                                                                  const datamunge_geometry_QuickhullOptions* options,
                                                                  int capture, datamunge_geometry_QuickhullResult* out);

/** @brief Releases every array of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_QuickhullResult_free(datamunge_geometry_QuickhullResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_QUICKHULL_H */
