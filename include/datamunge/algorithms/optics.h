/** @file optics.h
 *  @brief OPTICS density ordering (linear seed scan) with work counters, full traces, DBSCAN
 *  extraction, cluster summaries and reachability profiles.
 *
 *  Points are row-major n x d doubles. Distances are Euclidean with a long double hypot fallback
 *  when the double sum overflows.
 *
 *  C++: datamunge/algorithms/optics.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_OPTICS_H
#define DATAMUNGE_ALGORITHMS_OPTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Serial production counts (see the C++ OpticsWork). */
typedef struct datamunge_algorithms_OpticsWork {
  size_t neighborhood_queries;   /**< One per processed point. */
  size_t distance_calls;         /**< Distances computed. */
  size_t coordinate_differences; /**< Component differences. */
  size_t widened_distances;      /**< long double fallback distances. */
  size_t update_candidates;      /**< Neighbor occurrences inspected by updates. */
  size_t seed_insertions;        /**< First finite reachabilities. */
  size_t decreases;              /**< Strict reachability decreases. */
  size_t seed_scan_entries;      /**< Seed slots scanned. */
  size_t seed_extractions;       /**< Swap-with-last removals. */
} datamunge_algorithms_OpticsWork;

/** @brief One neighbor query; its neighbors are [neighbors_offset, +neighbors_size) of the run's neighbor arrays. */
typedef struct datamunge_algorithms_OpticsNeighborhood {
  size_t point;            /**< Queried point. */
  size_t neighbors_offset; /**< First neighbor. */
  size_t neighbors_size;   /**< Neighbors within eps (self included). */
  double core_distance;    /**< min_pts-th distance, or +inf. */
} datamunge_algorithms_OpticsNeighborhood;

/** @brief One reachability update candidate. */
typedef struct datamunge_algorithms_OpticsReachUpdate {
  size_t from;     /**< Core source. */
  size_t to;       /**< Neighbor. */
  double distance; /**< Neighbor distance. */
  double core;     /**< Source core distance. */
  double before;   /**< Previous reachability. */
  double proposed; /**< max(core, distance), 0 when processed. */
  double after;    /**< Committed reachability. */
  bool processed;  /**< Target already processed (skipped). */
  bool inserted;   /**< First discovery. */
  bool decreased;  /**< Strict decrease. */
} datamunge_algorithms_OpticsReachUpdate;

/** @brief One seed extraction; its seed list is [seeds_offset, +seeds_size) of the run's seed arrays. */
typedef struct datamunge_algorithms_OpticsSelection {
  size_t seeds_offset;     /**< First seed. */
  size_t seeds_size;       /**< Seeds before removal. */
  size_t winning_position; /**< First strict minimum position. */
  size_t point;            /**< Winning point. */
} datamunge_algorithms_OpticsSelection;

/** @brief One processed point. */
typedef struct datamunge_algorithms_OpticsVisit {
  size_t point;         /**< Appended point. */
  double core_distance; /**< Core distance. */
  double reachability;  /**< Reachability at the visit. */
  bool region_start;    /**< Chosen by the outer loop. */
} datamunge_algorithms_OpticsVisit;

/** @brief Ordering, distances, work and optional trace. Release with datamunge_algorithms_OpticsRun_free(). */
typedef struct datamunge_algorithms_OpticsRun {
  size_t* ordering;                       /**< Processing order (n). */
  double* reachability;                   /**< Per-point reachability (+inf undefined). */
  double* core_distance;                  /**< Per-point core distance (+inf undefined). */
  size_t n;                               /**< Points. */
  double eps;                             /**< Radius. */
  size_t min_pts;                         /**< Required neighbors including self. */
  datamunge_algorithms_OpticsWork work;   /**< Work counters. */
  /* Trace (capture only; NULL/zero otherwise). */
  datamunge_algorithms_OpticsNeighborhood* neighborhoods; /**< Neighbor queries. */
  size_t neighborhoods_size;                               /**< Count. */
  size_t* neighbor_ids;                                    /**< Concatenated neighbor ids. */
  double* neighbor_distances;                              /**< Concatenated neighbor distances. */
  size_t neighbors_size;                                   /**< Total neighbors. */
  datamunge_algorithms_OpticsReachUpdate* updates;         /**< Update candidates. */
  size_t updates_size;                                     /**< Count. */
  datamunge_algorithms_OpticsSelection* selections;        /**< Extractions. */
  size_t selections_size;                                  /**< Count. */
  size_t* seed_ids;                                        /**< Concatenated seed lists. */
  double* seed_reachabilities;                             /**< Concatenated seed priorities. */
  size_t seeds_size;                                       /**< Total seeds. */
  datamunge_algorithms_OpticsVisit* visits;                /**< Processed points. */
  size_t visits_size;                                      /**< Count. */
  size_t captured_entries;                                 /**< Charged units (2+ND+3N, 1+2K, 1, 1+2K, 1). */
} datamunge_algorithms_OpticsRun;

/** @brief Runs OPTICS.
 *  @param data Row-major n x d finite coordinates.  @param n Points.  @param d Dimension.
 *  @param eps Finite nonnegative radius.  @param min_pts Positive neighbor count.
 *  @param capture Nonzero to record the trace.  @param max_entries Capture quota (zero disables).
 *  @param out Receives the run; release with datamunge_algorithms_OpticsRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("OPTICS: actual capture quota",
 *          geometry); DATAMUNGE_OVERFLOW ("OPTICS: finite double distance required"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_run(const double* data, size_t n, size_t d, double eps,
                                                                 size_t min_pts, int capture, size_t max_entries,
                                                                 datamunge_algorithms_OpticsRun* out);

/** @brief Releases a run (NULL is accepted).  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_OpticsRun_free(datamunge_algorithms_OpticsRun* run);

/** @brief DBSCAN-equivalent labels at a cut (-1 noise).
 *  @param ordering Processing order.  @param ordering_size Its length.
 *  @param reachability Per-point reachability.  @param reachability_size Its length.
 *  @param core_distance Per-point core distance.  @param core_size Its length.
 *  @param eps_cluster Finite nonnegative cut.  @param labels Receives ordering_size labels.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("OPTICS result: ...", "OPTICS extraction: ...");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_extract_dbscan(const size_t* ordering, size_t ordering_size,
                                                                            const double* reachability, size_t reachability_size,
                                                                            const double* core_distance, size_t core_size,
                                                                            double eps_cluster, int* labels);

/** @brief Checks that a cut lies within a run's generating radius.
 *  @param eps The run radius.  @param min_pts The run neighbor count.  @param eps_cluster The cut.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("OPTICS extraction: cut must be within generating radius"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_check_cut(double eps, size_t min_pts, double eps_cluster);

/** @brief Cluster sizes and noise count of contiguous labels.
 *  @param labels Labels (-1 noise).  @param n Count.
 *  @param sizes Receives the per-cluster counts (release with datamunge_free(); NULL when no clusters).
 *  @param clusters Receives the cluster count.  @param noise Receives the noise count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_cluster_summary(const int* labels, size_t n, size_t** sizes,
                                                                             size_t* clusters, size_t* noise);

/** @brief Reachability plot values in processing order.
 *  @param ordering Processing order.  @param ordering_size Its length.
 *  @param reachability Per-point reachability.  @param reachability_size Its length.
 *  @param core_distance Per-point core distance.  @param core_size Its length.
 *  @param undefined_height Finite nonnegative ceiling; 0 selects 1.15 x the largest finite value (or 1).
 *  @param position Receives ordering_size positions.  @param displayed Receives the plotted heights.
 *  @param undefined Receives 1 where the reachability is infinite.  @param height Receives the ceiling used.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_reachability_profile(
    const size_t* ordering, size_t ordering_size, const double* reachability, size_t reachability_size,
    const double* core_distance, size_t core_size, double undefined_height, double* position, double* displayed,
    char* undefined, double* height);

/** @brief Demo data: three normal blobs of 40 (sd 0.2, 0.7, 0.35) around (0,0), (8,0), (4,7) and 12 uniform
 *  points in [-2, 10)^2, from a std::mt19937_64-compatible engine seeded 30 and the library samplers.
 *  @param out Receives 132 row-major (x, y) pairs.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_demo_data(double out[264]);

/** @brief Euclidean distance with the overflow fallback.
 *  @param a First point.  @param b Second point.  @param d Dimension.  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optics_euclidean(const double* a, const double* b, size_t d, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_OPTICS_H */
