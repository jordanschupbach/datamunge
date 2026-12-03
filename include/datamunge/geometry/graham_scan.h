/** @file graham_scan.h
 *  @brief Exact-sign polar-angle Graham scan with original identities, work counters and an
 *         optional compact stack-event trace.
 *
 *  Records are sorted by (x, y, input index) and equal coordinates collapse to their earliest
 *  record; the lowest (then leftmost) point is the pivot, the rest are sorted by exact angle
 *  (collinear rays near to far) and a single left-turn sweep keeps strict hull vertices. Both
 *  sorts are stable merge sorts, so the comparison counters differ from the original
 *  std::sort counts (the orders are identical: every key is distinct).
 *
 *  C++: datamunge/geometry/graham_scan.hpp wraps this API (graham_scan, graham_scan_analyze,
 *  graham_scan_trace).
 *
 *  Reference: R. L. Graham (1972), An efficient algorithm for determining the convex hull of a
 *  finite planar set, Information Processing Letters 1(4), 132-133.
 */
#ifndef DATAMUNGE_GEOMETRY_GRAHAM_SCAN_H
#define DATAMUNGE_GEOMETRY_GRAHAM_SCAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/convex_hull.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Preparation and scan work (C++ GrahamWork). */
typedef struct datamunge_geometry_GrahamWork {
  size_t input_points;              /**< Validated input records. */
  size_t distinct_points;           /**< Distinct coordinates. */
  size_t lexicographic_comparisons; /**< Record-sort comparisons. */
  size_t duplicate_comparisons;     /**< Adjacent equality comparisons. */
  size_t pivot_comparisons;         /**< Records examined for the pivot. */
  size_t angular_tests;             /**< Orientation calls of the polar sort. */
  size_t sweep_tests;               /**< Orientation calls of the sweep. */
  size_t pushes;                    /**< Stack pushes. */
  size_t pops;                      /**< Non-left-turn removals. */
  size_t max_stack;                 /**< Largest stack size. */
} datamunge_geometry_GrahamWork;

/** @brief One stack test, pop or push (indices refer to the ordered records). */
typedef struct datamunge_geometry_GrahamEvent {
  datamunge_geometry_HullAction action; /**< Test, pop or push. */
  size_t candidate;                     /**< Pending point. */
  size_t point;                         /**< Edited point, or the candidate for a test. */
  size_t a;                             /**< Test's next-to-top point, else 0. */
  size_t b;                             /**< Test's top point, else 0. */
  int turn;                             /**< Test sign, else 0. */
  size_t stack_size;                    /**< Stack size after the event. */
} datamunge_geometry_GrahamEvent;

/** @brief Hull, identities, work and (capture mode) the scan order and events.
 *  Release with datamunge_geometry_GrahamTrace_free(). */
typedef struct datamunge_geometry_GrahamTrace {
  datamunge_geometry_Point2D* hull;             /**< Unclosed strict hull, counterclockwise. */
  size_t* input_indices;                        /**< Earliest input index of each hull point. */
  size_t hull_count;                            /**< Hull size. */
  datamunge_geometry_GrahamWork work;           /**< Work counters. */
  datamunge_geometry_HullIndexedPoint* ordered; /**< Scan order, pivot first (capture only). */
  size_t ordered_count;                         /**< Its size. */
  datamunge_geometry_GrahamEvent* events;       /**< Stack events (capture only). */
  size_t event_count;                           /**< Their number. */
} datamunge_geometry_GrahamTrace;

/** @brief Releases every array of @p trace and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_geometry_GrahamTrace_free(datamunge_geometry_GrahamTrace* trace);

/** @brief Runs the Graham kernel.
 *  @param points Input points.  @param n Their number.
 *  @param options Caps; zero disables (NULL for the C++ defaults, 1000000 each).
 *  @param capture Nonzero to keep the scan order and events.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT "Graham requires finite coordinates"; DATAMUNGE_LENGTH_ERROR
 *          ("Graham point quota", "Graham event quota", "Graham work overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_graham_scan_run(const datamunge_geometry_Point2D* points, size_t n,
                                                                    const datamunge_geometry_ConvexHullOptions* options,
                                                                    int capture, datamunge_geometry_GrahamTrace* out);

/** @brief Uncapped hull that also adds angular_tests + sweep_tests to @p orientation_tests
 *         (left unchanged on failure).
 *  @param points Input points.  @param n Their number.  @param orientation_tests Counter.
 *  @param out Receives the result (no capture; zeroed on failure).
 *  @return As datamunge_geometry_graham_scan_run(); DATAMUNGE_OVERFLOW "Graham accumulating
 *          counter overflow". */
DATAMUNGE_C_API datamunge_status datamunge_geometry_graham_scan_counted(const datamunge_geometry_Point2D* points,
                                                                        size_t n, long long* orientation_tests,
                                                                        datamunge_geometry_GrahamTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_GRAHAM_SCAN_H */
