/** @file consensus_clustering.h
 *  @brief Consensus clustering (Monti et al. 2003): pairwise co-sampling and co-assignment
 *         counts over repeated row subsamples, with k-means or a caller partitioner.
 *
 *  Subsamples are drawn without replacement from an MT19937-64 stream seeded with the options'
 *  seed (datamunge_stats_subsample_draw_rows order) and keep their original row order.
 *  C++: datamunge/stats/consensus_clustering.hpp (consensus_clustering) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONSENSUS_CLUSTERING_H
#define DATAMUNGE_STATS_CONSENSUS_CLUSTERING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/kmeans.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls for fixed-count clustering of subsamples (C++ ConsensusClusteringOptions). */
typedef struct datamunge_stats_ConsensusClusteringOptions {
  size_t clusters;        /**< Requested number of clusters in each subsample. Default 2. */
  size_t subsamples;      /**< Number of independent subsample draws. Default 100. */
  double sample_fraction; /**< Fraction of rows retained, rounded down. Default 0.8. */
  uint64_t seed;          /**< Seed of the subsampling stream. Default 1. */
} datamunge_stats_ConsensusClusteringOptions;

/** @brief Pairwise counts and probabilities (C++ ConsensusClusteringResult); n x n row-major,
 *         library-allocated, released with datamunge_stats_ConsensusClusteringResult_free(). */
typedef struct datamunge_stats_ConsensusClusteringResult {
  uint64_t* co_sampled;  /**< Number of draws containing both observations. */
  uint64_t* co_assigned; /**< Number of those draws giving them equal labels. */
  double* probability;   /**< co_assigned / co_sampled, NaN when never co-sampled. */
  size_t n;              /**< Matrix order (number of observations). */
  size_t sample_size;    /**< Rows drawn per subsample. */
} datamunge_stats_ConsensusClusteringResult;

/** @brief Partitions one subsample (C++ ConsensusPartitioner).
 *  @param user Caller data.
 *  @param observations Row-major @p rows x @p cols subsample.
 *  @param rows Rows.  @param cols Columns.  @param clusters Requested cluster count.
 *  @param labels Room for @p rows labels; receives min(*count, rows) of them.
 *  @param count Receives the number of labels the partitioner produced (must equal rows).
 *  @return DATAMUNGE_OK or an error status that stops the estimate. */
typedef datamunge_status (*datamunge_stats_ConsensusPartitioner)(void* user, const double* observations, size_t rows,
                                                                 size_t cols, size_t clusters, size_t* labels,
                                                                 size_t* count);

/** @brief The documented defaults {2, 100, 0.8, 1}. */
DATAMUNGE_C_API datamunge_stats_ConsensusClusteringOptions datamunge_stats_ConsensusClusteringOptions_default(void);

/** @brief Releases the matrices of @p result and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_ConsensusClusteringResult_free(datamunge_stats_ConsensusClusteringResult* result);

/** @brief Consensus co-assignment for a caller-supplied partitioner.
 *  @param observations Row-major @p rows x @p cols finite observations.
 *  @param rows Rows.  @param cols Columns.
 *  @param partition Called once per subsample.  @param user Passed to @p partition.
 *  @param options Controls.  @param out Receives the result (released with _free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("consensus clustering: partitioner must be
 *          callable", "consensus clustering: invalid observations or controls", "consensus
 *          clustering: fewer sampled rows than requested clusters", "consensus clustering:
 *          partition size must match the subsample"); DATAMUNGE_LENGTH_ERROR ("consensus
 *          clustering: dense pairwise matrices exceed storage capacity"); DATAMUNGE_DOMAIN_ERROR
 *          ("consensus clustering: partition has the wrong number of nonempty clusters"); the
 *          partitioner's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_clustering(
    const double* observations, size_t rows, size_t cols, datamunge_stats_ConsensusPartitioner partition, void* user,
    const datamunge_stats_ConsensusClusteringOptions* options, datamunge_stats_ConsensusClusteringResult* out);

/** @brief Consensus co-assignment with k-means on each subsample (translated to its first row
 *         and scaled, see the k-means helpers); the cluster count comes from @p options.
 *  @param clustering K-means controls (n_init, max_iterations positive; tolerance finite > 0).
 *  @return As datamunge_stats_consensus_clustering(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("consensus clustering: invalid k-means controls") and the k-means errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_clustering_kmeans(
    const double* observations, size_t rows, size_t cols, const datamunge_stats_ConsensusClusteringOptions* options,
    const datamunge_stats_KMeansOptions* clustering, datamunge_stats_ConsensusClusteringResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONSENSUS_CLUSTERING_H */
