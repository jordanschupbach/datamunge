/** @file convex_hull.h
 *  @brief Andrew's monotone-chain convex hull with exact orientation signs, work counters and an
 *         optional stack-event trace; seeded Gaussian point clouds.
 *
 *  Points are sorted by (x, y, input index) with a stable merge sort, equal coordinates are
 *  collapsed to their earliest record, and two chain scans keep strict left turns
 *  (geometry/orientation.h).
 *
 *  C++: datamunge/geometry/convex_hull.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_CONVEX_HULL_H
#define DATAMUNGE_GEOMETRY_CONVEX_HULL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps; zero disables (C++ defaults 1000000 each). */
typedef struct datamunge_geometry_ConvexHullOptions {
  size_t max_points; /**< Input record cap, including duplicates. */
  size_t max_events; /**< Trace event cap. */
} datamunge_geometry_ConvexHullOptions;

/** @brief A distinct coordinate with its earliest input index. */
typedef struct datamunge_geometry_HullIndexedPoint {
  datamunge_geometry_Point2D point; /**< Coordinate. */
  size_t input_index;               /**< Earliest matching input index. */
} datamunge_geometry_HullIndexedPoint;

/** @brief Work counters. */
typedef struct datamunge_geometry_ConvexHullWork {
  size_t input_points;          /**< Validated input count. */
  size_t distinct_points;       /**< Unique coordinates. */
  size_t sort_comparisons;      /**< Merge-sort comparator calls. */
  size_t duplicate_comparisons; /**< Adjacent equality tests. */
  size_t orientation_tests;     /**< Exact orientation calls. */
  size_t pushes;                /**< Chain pushes. */
  size_t pops;                  /**< Non-left-turn removals. */
  size_t max_stack;             /**< Largest single-chain length. */
} datamunge_geometry_ConvexHullWork;

/** @brief Scan direction (values match C++ HullPass). */
typedef enum datamunge_geometry_HullPass {
  DATAMUNGE_GEOMETRY_HULL_LOWER = 0, /**< Left-to-right lower scan. */
  DATAMUNGE_GEOMETRY_HULL_UPPER = 1  /**< Right-to-left upper scan. */
} datamunge_geometry_HullPass;

/** @brief Stack action (values match C++ HullAction). */
typedef enum datamunge_geometry_HullAction {
  DATAMUNGE_GEOMETRY_HULL_TEST = 0, /**< Orientation test. */
  DATAMUNGE_GEOMETRY_HULL_POP = 1,  /**< Pop of a non-left-turn top. */
  DATAMUNGE_GEOMETRY_HULL_PUSH = 2  /**< Push of the candidate. */
} datamunge_geometry_HullAction;

/** @brief One scan event (indices refer to the sorted distinct records). */
typedef struct datamunge_geometry_HullEvent {
  datamunge_geometry_HullPass pass;     /**< Scan direction. */
  datamunge_geometry_HullAction action; /**< Test, pop or push. */
  size_t candidate;                     /**< Pending point. */
  size_t point;                         /**< Edited point, or the candidate for a test. */
  size_t a;                             /**< Test's next-to-top point, else 0. */
  size_t b;                             /**< Test's top point, else 0. */
  int turn;                             /**< Test sign, else 0. */
  size_t stack_size;                    /**< Stack size after the event. */
} datamunge_geometry_HullEvent;

/** @brief Hull, identities, work and (record mode) the trace. Release with
 *  datamunge_geometry_ConvexHullTrace_free(). */
typedef struct datamunge_geometry_ConvexHullTrace {
  datamunge_geometry_Point2D* hull;             /**< Unclosed strict hull, counterclockwise. */
  size_t* input_indices;                        /**< Earliest input index of each hull point. */
  size_t hull_count;                            /**< Hull size. */
  datamunge_geometry_ConvexHullWork work;       /**< Work counters. */
  datamunge_geometry_HullIndexedPoint* sorted;  /**< Sorted distinct records. */
  size_t sorted_count;                          /**< Their number. */
  datamunge_geometry_HullEvent* events;         /**< Stack events (record mode). */
  size_t event_count;                           /**< Their number. */
  size_t* lower;                                /**< Final lower stack (record mode). */
  size_t lower_count;                           /**< Its size. */
  size_t* upper;                                /**< Final upper stack (record mode). */
  size_t upper_count;                           /**< Its size. */
} datamunge_geometry_ConvexHullTrace;

/** @brief Returns the default caps (1000000 each). */
DATAMUNGE_C_API datamunge_geometry_ConvexHullOptions datamunge_geometry_ConvexHullOptions_default(void);

/** @brief Runs the hull kernel.
 *  @param points Input points.  @param n Their number.  @param options Caps (NULL for defaults).
 *  @param record Nonzero to keep events and the final chains.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("convex hull: nonfinite coordinate");
 *          DATAMUNGE_LENGTH_ERROR ("convex hull: complete point cap", "convex hull: actual event cap",
 *          "convex hull: counter overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_convex_hull_run(const datamunge_geometry_Point2D* points, size_t n,
                                                                    const datamunge_geometry_ConvexHullOptions* options,
                                                                    int record, datamunge_geometry_ConvexHullTrace* out);

/** @brief Releases every array of @p trace (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_ConvexHullTrace_free(datamunge_geometry_ConvexHullTrace* trace);

/** @brief Independent standard-normal (x, y) pairs from a MersenneTwister32 seeded with @p seed
 *         (datamunge_random_normal over its source).
 *  @param count Number of points.  @param seed Engine seed.  @param max_points Cap; zero disables.
 *  @param out Receives @p count points (release with datamunge_free(); NULL when empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("normal points: complete count cap");
 *          DATAMUNGE_OVERFLOW ("normal points: nonfinite draw"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_sample_gaussian_points(size_t count, uint32_t seed,
                                                                           size_t max_points,
                                                                           datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_CONVEX_HULL_H */
