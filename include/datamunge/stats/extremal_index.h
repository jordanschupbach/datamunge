/** @file extremal_index.h
 *  @brief Extremal index of a stationary series above a threshold (intervals or runs
 *         estimator, optional cluster-bootstrap interval) and runs declustering.
 *
 *  The intervals estimator (Ferro and Segers 2003) uses the inter-exceedance times T_i:
 *  theta = min(1, 2 (sum T_i)^2 / ((N-1) sum T_i^2)) when every T_i <= 2, otherwise
 *  min(1, 2 (sum (T_i - 1))^2 / ((N-1) sum (T_i - 1)(T_i - 2))); its run length is the
 *  ceil(theta N)-th largest gap. The runs estimator (Smith and Weissman 1994) is the number of
 *  clusters (gaps longer than run_length start one) over N. The bootstrap resamples whole
 *  clusters with a SplitMix64 engine and reports type-7 percentile limits.
 *
 *  C++: datamunge/stats/extremal_index.hpp wraps this API.
 *
 *  Reference: C. A. T. Ferro and J. Segers (2003), Inference for clusters of extreme values,
 *  Journal of the Royal Statistical Society B 65(2), 545-556; R. L. Smith and I. Weissman
 *  (1994), Estimating the extremal index, Journal of the Royal Statistical Society B 56(3),
 *  515-528.
 */
#ifndef DATAMUNGE_STATS_EXTREMAL_INDEX_H
#define DATAMUNGE_STATS_EXTREMAL_INDEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Estimator. */
typedef enum datamunge_stats_ExtremalIndexMethod {
  DATAMUNGE_STATS_EXTREMAL_INTERVALS = 0, /**< Ferro-Segers intervals estimator. */
  DATAMUNGE_STATS_EXTREMAL_RUNS = 1       /**< Smith-Weissman runs estimator. */
} datamunge_stats_ExtremalIndexMethod;

/** @brief Settings (C++ defaults: intervals, 1, 0, 0.95, 1). */
typedef struct datamunge_stats_ExtremalIndexOptions {
  int method;        /**< A datamunge_stats_ExtremalIndexMethod. */
  size_t run_length; /**< Runs method: a gap above this starts a new cluster (at least 1). */
  size_t bootstrap;  /**< Cluster-bootstrap replicates (0: none). */
  double confidence; /**< Interval level in (0, 1). */
  uint64_t seed;     /**< Bootstrap SplitMix64 seed. */
} datamunge_stats_ExtremalIndexOptions;

/** @brief Estimate (no owned storage). */
typedef struct datamunge_stats_ExtremalIndex {
  double threshold;    /**< u. */
  size_t observations; /**< n. */
  size_t exceedances;  /**< N_u. */
  double theta;        /**< Estimated extremal index in (0, 1]. */
  bool all_gaps_short; /**< Intervals: every gap was at most 2. */
  size_t clusters;     /**< Number of clusters. */
  size_t run_length;   /**< Run length defining the clusters (intervals: estimated, 0 if undefined). */
  double lower;        /**< Bootstrap lower limit (NaN without bootstrap or with one cluster). */
  double upper;        /**< Bootstrap upper limit. */
  size_t bootstrap;    /**< Replicates used. */
} datamunge_stats_ExtremalIndex;

/** @brief Estimates the extremal index.
 *  @param data Series of @p n finite values.
 *  @param n Length.
 *  @param threshold Finite threshold u.
 *  @param options Settings.
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (bad run length or confidence, nonfinite
 *          data or threshold, fewer than 2 exceedances); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_extremal_index(const double* data, size_t n, double threshold,
                                                                const datamunge_stats_ExtremalIndexOptions* options,
                                                                datamunge_stats_ExtremalIndex* out);

/** @brief Library-owned runs declustering. Release with datamunge_stats_Declustered_free(). */
typedef struct datamunge_stats_Declustered {
  size_t* exceedance_index;      /**< Time index of each exceedance. */
  size_t* cluster;               /**< Cluster number (0-based) of each exceedance. */
  size_t exceedance_count;       /**< Number of exceedances. */
  double* cluster_maxima;        /**< Largest value of each cluster. */
  size_t* cluster_maximum_index; /**< Time of each cluster maximum (first if tied). */
  size_t cluster_count;          /**< Number of clusters. */
} datamunge_stats_Declustered;

/** @brief Releases a declustering and zeroes it (NULL is accepted).
 *  @param d The declustering. */
DATAMUNGE_C_API void datamunge_stats_Declustered_free(datamunge_stats_Declustered* d);

/** @brief Runs declustering: a gap above @p run_length between exceedances starts a cluster.
 *  @param data Series of @p n finite values.
 *  @param n Length.
 *  @param threshold Finite threshold.
 *  @param run_length Run length.
 *  @param out Receives the clusters.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (nonfinite data or threshold);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_decluster(const double* data, size_t n, double threshold,
                                                           size_t run_length, datamunge_stats_Declustered* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EXTREMAL_INDEX_H */
