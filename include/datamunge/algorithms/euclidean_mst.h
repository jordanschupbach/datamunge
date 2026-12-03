/** @file euclidean_mst.h
 *  @brief Euclidean minimum spanning tree of planar points: the complete hypot-weighted graph in
 *         lexicographic pair order fed to the stable Kruskal kernel (kruskal.h).
 *
 *  C++: datamunge/algorithms/euclidean_mst.hpp wraps this API
 *  (datamunge::algorithms::euclidean_mst_pair_count, euclidean_minimum_spanning_tree,
 *  euclidean_minimum_spanning_tree_work, euclidean_minimum_spanning_tree_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_EUCLIDEAN_MST_H
#define DATAMUNGE_ALGORITHMS_EUCLIDEAN_MST_H

#include <datamunge/algorithms/kruskal.h>
#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Pair-distance and Kruskal work. */
typedef struct datamunge_algorithms_EuclideanMstWork {
  size_t distance_evaluations;             /**< Complete pair count n(n-1)/2. */
  datamunge_algorithms_KruskalWork kruskal; /**< Kruskal counters. */
} datamunge_algorithms_EuclideanMstWork;

/** @brief Tree and work. Release with datamunge_algorithms_EuclideanMstOutcome_free(). */
typedef struct datamunge_algorithms_EuclideanMstOutcome {
  datamunge_algorithms_MinimumSpanningTree result; /**< Tree (library-allocated edges). */
  datamunge_algorithms_EuclideanMstWork work;      /**< Counters. */
} datamunge_algorithms_EuclideanMstOutcome;

/** @brief Input copy, Kruskal trace and counts. Release with datamunge_algorithms_EuclideanMstTrace_free(). */
typedef struct datamunge_algorithms_EuclideanMstTrace {
  datamunge_algorithms_Point2D* points;   /**< Copy of the validated input. */
  size_t point_count;                     /**< Number of points. */
  datamunge_algorithms_KruskalTrace kruskal; /**< Complete edges, decisions and outcome. */
  size_t distance_evaluations;            /**< Complete-pair distance calls. */
  size_t captured_entries;                /**< point_count + kruskal.captured_entries. */
} datamunge_algorithms_EuclideanMstTrace;

/** @brief Releases @p o's edges and zeroes it (NULL is allowed).
 *  @param o The outcome. */
DATAMUNGE_C_API void datamunge_algorithms_EuclideanMstOutcome_free(datamunge_algorithms_EuclideanMstOutcome* o);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EuclideanMstTrace_free(datamunge_algorithms_EuclideanMstTrace* t);

/** @brief Number of unordered pairs n(n-1)/2, checked against container limits.
 *  @param point_count n.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Euclidean MST vertex container geometry exceeded",
 *          "Euclidean MST pair count overflow", "Euclidean MST edge container geometry exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euclidean_mst_pair_count(size_t point_count, size_t* out);

/** @brief Euclidean minimum spanning tree with work counts.
 *  @param points Points (may be NULL when @p n is 0).
 *  @param n Number of points.
 *  @param out Receives the outcome; release with datamunge_algorithms_EuclideanMstOutcome_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Euclidean MST requires finite coordinates");
 *          DATAMUNGE_LENGTH_ERROR (pair count limits); DATAMUNGE_OVERFLOW ("Euclidean MST coordinate
 *          difference overflow", "Euclidean MST distance overflow", Kruskal total); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euclidean_minimum_spanning_tree_work(
    const datamunge_algorithms_Point2D* points, size_t n, datamunge_algorithms_EuclideanMstOutcome* out);

/** @brief As the work call, recording the complete edges and Kruskal decisions.
 *  @param points Points.
 *  @param n Number of points.
 *  @param max_entries Cap on points + pairs + steps; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_EuclideanMstTrace_free().
 *  @return As the work call; DATAMUNGE_LENGTH_ERROR ("Euclidean MST capture geometry overflow",
 *          "Euclidean MST initial capture limit exceeded", "kruskal capture limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euclidean_minimum_spanning_tree_trace(
    const datamunge_algorithms_Point2D* points, size_t n, size_t max_entries,
    datamunge_algorithms_EuclideanMstTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EUCLIDEAN_MST_H */
