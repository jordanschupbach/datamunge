/** @file jarvis_march.h
 *  @brief Exact-sign Jarvis march (gift wrapping) over lexicographically sorted distinct
 *         records, with original identities, work counters and an optional candidate trace.
 *
 *  Records are sorted by (x, y, input index) with a stable merge sort (the order is unique;
 *  sort_comparisons differs from the original std::sort count) and equal coordinates collapse
 *  to their earliest record.
 *
 *  C++: datamunge/geometry/jarvis_march.hpp wraps this API (jarvis_march,
 *  jarvis_march_analyze, jarvis_march_trace).
 *
 *  Reference: R. A. Jarvis (1973), On the identification of the convex hull of a finite set of
 *  points in the plane, Information Processing Letters 2(1), 18-21.
 */
#ifndef DATAMUNGE_GEOMETRY_JARVIS_MARCH_H
#define DATAMUNGE_GEOMETRY_JARVIS_MARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/convex_hull.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Preparation and wrapping work (C++ JarvisWork). */
typedef struct datamunge_geometry_JarvisWork {
  size_t input_points;          /**< Validated input records. */
  size_t distinct_points;       /**< Distinct coordinates. */
  size_t sort_comparisons;      /**< Record-sort comparisons. */
  size_t duplicate_comparisons; /**< Adjacent equality tests. */
  size_t orientation_tests;     /**< Exact orientation calls. */
  size_t collinear_tests;       /**< Same-ray farthest comparisons. */
  size_t candidate_updates;     /**< Incumbent changes. */
  size_t wrap_steps;            /**< Hull-edge scans. */
} datamunge_geometry_JarvisWork;

/** @brief Event phase (values match C++ JarvisAction). */
typedef enum datamunge_geometry_JarvisAction {
  DATAMUNGE_GEOMETRY_JARVIS_START = 0,  /**< Origin emission and seed choice. */
  DATAMUNGE_GEOMETRY_JARVIS_TEST = 1,   /**< Orientation (and farthest) test. */
  DATAMUNGE_GEOMETRY_JARVIS_SELECT = 2  /**< Completed selection for the edge. */
} datamunge_geometry_JarvisAction;

/** @brief One Start/Test/Select record (indices refer to the sorted records). */
typedef struct datamunge_geometry_JarvisEvent {
  datamunge_geometry_JarvisAction action; /**< Phase. */
  size_t step;                            /**< Hull-edge scan. */
  size_t origin;                          /**< Current hull vertex. */
  size_t before;                          /**< Incumbent before. */
  size_t examined;                        /**< Tested point (Test only, else 0). */
  size_t after;                           /**< Incumbent after. */
  int turn;                               /**< Orientation sign (Test only). */
  bool farther;                           /**< Same-ray farthest outcome (zero-turn Test only). */
} datamunge_geometry_JarvisEvent;

/** @brief Hull, identities, work and (capture mode) sorted records and events.
 *  Release with datamunge_geometry_JarvisTrace_free(). */
typedef struct datamunge_geometry_JarvisTrace {
  datamunge_geometry_Point2D* hull;            /**< Strict hull without repeated first point. */
  size_t* input_indices;                       /**< Earliest input index of each hull point. */
  size_t hull_count;                           /**< Hull size. */
  datamunge_geometry_JarvisWork work;          /**< Work counters. */
  datamunge_geometry_HullIndexedPoint* sorted; /**< Sorted distinct records (capture only). */
  size_t sorted_count;                         /**< Their number. */
  datamunge_geometry_JarvisEvent* events;      /**< Events (capture only). */
  size_t event_count;                          /**< Their number. */
} datamunge_geometry_JarvisTrace;

/** @brief Releases every array of @p trace and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_geometry_JarvisTrace_free(datamunge_geometry_JarvisTrace* trace);

/** @brief Runs the Jarvis kernel.
 *  @param points Input points.  @param n Their number.
 *  @param options Caps; zero disables (NULL for the C++ defaults, 1000000 each).
 *  @param capture Nonzero to keep sorted records and events.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT "Jarvis finite points required"; DATAMUNGE_LENGTH_ERROR
 *          ("Jarvis complete point cap", "Jarvis event cap", "Jarvis work overflow");
 *          DATAMUNGE_LOGIC_ERROR "Jarvis strict-vertex cycle invariant"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jarvis_march_run(const datamunge_geometry_Point2D* points, size_t n,
                                                                     const datamunge_geometry_ConvexHullOptions* options,
                                                                     int capture, datamunge_geometry_JarvisTrace* out);

/** @brief Uncapped hull that also adds orientation_tests to @p orientation_tests (unchanged on failure).
 *  @param points Input points.  @param n Their number.  @param orientation_tests Counter.
 *  @param out Receives the result (zeroed on failure).
 *  @return As datamunge_geometry_jarvis_march_run(); DATAMUNGE_OVERFLOW "Jarvis accumulating
 *          counter overflow". */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jarvis_march_counted(const datamunge_geometry_Point2D* points,
                                                                         size_t n, long long* orientation_tests,
                                                                         datamunge_geometry_JarvisTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_JARVIS_MARCH_H */
