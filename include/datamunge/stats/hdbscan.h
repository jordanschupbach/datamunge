/** @file hdbscan.h
 *  @brief HDBSCAN clustering: exact mutual-reachability minimum spanning tree, minimum-size
 *         condensation and excess-of-mass cluster selection.
 *
 *  C++: datamunge/stats/hdbscan.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_HDBSCAN_H
#define DATAMUNGE_STATS_HDBSCAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Clustering controls (C++ defaults: 5, 0, false). */
typedef struct datamunge_stats_HdbscanOptions {
  size_t min_cluster_size;  /**< Smallest retained cluster, at least two. */
  size_t min_samples;       /**< Core-distance neighbor rank including the point itself; 0 uses min_cluster_size. */
  int allow_single_cluster; /**< Nonzero lets excess of mass select the root. */
} datamunge_stats_HdbscanOptions;

/** @brief Mutual-reachability minimum spanning tree edge. */
typedef struct datamunge_stats_HdbscanMstEdge {
  size_t first;    /**< First point index. */
  size_t second;   /**< Second point index, greater than first. */
  double distance; /**< Maximum of Euclidean distance and both endpoint core distances. */
} datamunge_stats_HdbscanMstEdge;

/** @brief Outgoing split of a condensed cluster. */
typedef struct datamunge_stats_HdbscanCondensedEdge {
  size_t parent;      /**< Condensed cluster identifier. */
  size_t child;       /**< Point index below n, or condensed cluster identifier at or above n. */
  long double lambda; /**< Inverse mutual-reachability distance of the split (infinity at zero distance). */
  size_t child_size;  /**< Number of points descending into the child at the split. */
} datamunge_stats_HdbscanCondensedEdge;

/** @brief Condensed cluster. */
typedef struct datamunge_stats_HdbscanCluster {
  size_t id;                /**< Unique condensed cluster identifier, starting at n for the root. */
  size_t birth_size;        /**< Number of points at birth. */
  long double birth_lambda; /**< Density at which the cluster first appears, zero for the root. */
  long double stability;    /**< Sum of each birth member's persistence beyond the birth density. */
  int selected;             /**< Nonzero if excess of mass retains the cluster. */
} datamunge_stats_HdbscanCluster;

/** @brief Fitted HDBSCAN model; arrays are library-allocated (release with
 *  datamunge_stats_HdbscanFit_clear()). */
typedef struct datamunge_stats_HdbscanFit {
  int64_t* labels;                                     /**< n zero-based labels, -1 for noise. */
  double* core_distances;                              /**< n core distances. */
  size_t n;                                            /**< Number of points. */
  datamunge_stats_HdbscanMstEdge* minimum_spanning_tree; /**< mst_count edges sorted by distance, endpoints. */
  size_t mst_count;                                    /**< n - 1. */
  datamunge_stats_HdbscanCondensedEdge* condensed_tree; /**< condensed_count outgoing splits. */
  size_t condensed_count;                              /**< Number of condensed edges. */
  datamunge_stats_HdbscanCluster* clusters;            /**< cluster_count clusters in identifier order. */
  size_t cluster_count;                                /**< Number of condensed clusters (root included). */
} datamunge_stats_HdbscanFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_HdbscanFit_clear(datamunge_stats_HdbscanFit* fit);

/** @brief Clusters the rows of @p observations.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HDBSCAN: invalid dimensions, controls or
 *          observations"); DATAMUNGE_LENGTH_ERROR ("HDBSCAN: hierarchy exceeds storage capacity");
 *          DATAMUNGE_OVERFLOW ("HDBSCAN: Euclidean distance exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_hdbscan(datamunge_cmat_f64 observations,
                                                            const datamunge_stats_HdbscanOptions* options,
                                                            datamunge_stats_HdbscanFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HDBSCAN_H */
