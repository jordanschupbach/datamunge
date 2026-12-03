/** @file silhouette.h
 *  @brief Per-observation and per-cluster silhouette widths from dissimilarities.
 *
 *  C++: datamunge/stats/silhouette.hpp wraps this API.
 *
 *  References: Rousseeuw (1987), Silhouettes: a graphical aid to the interpretation and
 *  validation of cluster analysis, J. Comput. Appl. Math. 20.
 */
#ifndef DATAMUNGE_STATS_SILHOUETTE_H
#define DATAMUNGE_STATS_SILHOUETTE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Assigned and neighboring cluster and the means underlying one silhouette width. */
typedef struct datamunge_stats_SilhouetteObservation {
  size_t cluster;       /**< Original input cluster label. */
  size_t neighbor;      /**< Closest other cluster label (first in ascending order for a tie). */
  double within_mean;   /**< Mean dissimilarity to the other members of the assigned cluster. */
  double neighbor_mean; /**< Minimum mean dissimilarity to all members of another cluster. */
  double width;         /**< (neighbor_mean - within_mean) / max of both; zero for a singleton. */
} datamunge_stats_SilhouetteObservation;

/** @brief Mean silhouette width within one cluster. */
typedef struct datamunge_stats_SilhouetteCluster {
  size_t label;      /**< Original cluster label. */
  size_t count;      /**< Number of observations assigned to this cluster. */
  double mean_width; /**< Average silhouette width of those observations. */
} datamunge_stats_SilhouetteCluster;

/** @brief Silhouette widths in observation order and summaries in ascending label order.
 *  Release the arrays with datamunge_stats_SilhouetteResult_free(). */
typedef struct datamunge_stats_SilhouetteResult {
  datamunge_stats_SilhouetteObservation* observations; /**< One entry per row (datamunge_alloc). */
  size_t observation_count;                            /**< Number of rows. */
  datamunge_stats_SilhouetteCluster* clusters;         /**< One entry per cluster, by label (datamunge_alloc). */
  size_t cluster_count;                                /**< Number of distinct labels. */
  double mean_width;                                   /**< Average over individual observations. */
} datamunge_stats_SilhouetteResult;

/** @brief Releases the arrays of @p result (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_SilhouetteResult_free(datamunge_stats_SilhouetteResult* result);

/** @brief Silhouette widths of a partition from pairwise dissimilarities.
 *
 *  Each pair is averaged as the midpoint of d(i,j) and d(j,i) in long double; the mean within a
 *  cluster excludes the observation itself. A singleton, or zero within- and between-cluster
 *  means, gives width zero.
 *  @param dissimilarities Finite nonnegative square symmetric matrix with a zero diagonal
 *         (symmetric to 64 epsilon relative).
 *  @param labels One label per row, at least two distinct labels.
 *  @param label_count Number of labels.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("silhouette analysis: ..." for sizes,
 *          diagonal, symmetry or fewer than two clusters) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_silhouette_analysis(datamunge_cmat_f64 dissimilarities,
                                                                     const size_t* labels, size_t label_count,
                                                                     datamunge_stats_SilhouetteResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SILHOUETTE_H */
