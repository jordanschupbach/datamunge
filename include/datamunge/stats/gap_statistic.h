/** @file gap_statistic.h
 *  @brief Gap statistic (Tibshirani, Walther and Hastie 2001) for choosing a cluster count:
 *         observed log within-cluster dispersion against uniform reference datasets drawn from
 *         a principal-component or axis-aligned bounding box.
 *
 *  Dispersions are computed in long double on data translated to its first row and scaled
 *  (the k-means helpers' normalization). Reference coordinates are uniform draws
 *  (MT19937-64 output >> 11 times 2^-53) along each box axis, interpolated with a monotone
 *  lerp (P0811R3).
 *  C++: datamunge/stats/gap_statistic.hpp (gap_statistic) wraps this API.
 */
#ifndef DATAMUNGE_STATS_GAP_STATISTIC_H
#define DATAMUNGE_STATS_GAP_STATISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/kmeans.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Orientation of the reference box (C++ GapReference). */
typedef enum datamunge_stats_GapReference {
  DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX = 0, /**< Observed principal axes, null axes dropped. */
  DATAMUNGE_STATS_GAP_REFERENCE_AXIS_ALIGNED_BOX = 1         /**< Original feature axes. */
} datamunge_stats_GapReference;

/** @brief Controls (C++ GapStatisticOptions). */
typedef struct datamunge_stats_GapStatisticOptions {
  size_t max_clusters;      /**< Largest candidate, below the number of observations. Default 8. */
  size_t reference_samples; /**< Independent null datasets, at least two. Default 50. */
  uint64_t seed;            /**< Seed of the reference draws. Default 1. */
  int reference;            /**< A datamunge_stats_GapReference. Default principal-component box. */
} datamunge_stats_GapStatisticOptions;

/** @brief One candidate cluster count (C++ GapStatisticEntry). */
typedef struct datamunge_stats_GapStatisticEntry {
  size_t clusters;                      /**< Number of clusters. */
  double log_dispersion;                /**< Log observed within-cluster sum of squares. */
  double reference_mean_log_dispersion; /**< Mean null log dispersion. */
  double gap;                           /**< Null mean minus observed log dispersion. */
  double simulation_error;              /**< Null standard deviation times sqrt(1 + 1/B). */
} datamunge_stats_GapStatisticEntry;

/** @brief Gap table (C++ GapStatisticResult); release with datamunge_stats_GapStatisticResult_free(). */
typedef struct datamunge_stats_GapStatisticResult {
  datamunge_stats_GapStatisticEntry* entries; /**< Rows for k = 1..count (library-allocated). */
  size_t count;                               /**< Number of entries. */
  size_t selected_clusters; /**< First k with gap(k) >= gap(k+1) - simulation_error(k+1), else the largest k. */
} datamunge_stats_GapStatisticResult;

/** @brief Partitions a dataset into @p clusters clusters (C++ GapPartitioner).
 *  @param user Caller data.
 *  @param observations Row-major @p rows x @p cols data (observed or a reference sample).
 *  @param rows Rows.  @param cols Columns.  @param clusters Requested count (2..max_clusters).
 *  @param labels Room for @p rows labels; receives min(*count, rows) of them.
 *  @param count Receives the number of labels produced (must equal rows).
 *  @return DATAMUNGE_OK or an error status that stops the computation. */
typedef datamunge_status (*datamunge_stats_GapPartitioner)(void* user, const double* observations, size_t rows,
                                                           size_t cols, size_t clusters, size_t* labels,
                                                           size_t* count);

/** @brief The documented defaults {8, 50, 1, principal-component box}. */
DATAMUNGE_C_API datamunge_stats_GapStatisticOptions datamunge_stats_GapStatisticOptions_default(void);

/** @brief Releases the entries of @p result and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_GapStatisticResult_free(datamunge_stats_GapStatisticResult* result);

/** @brief Gap statistic for a caller-supplied partitioner.
 *  @param observations Row-major @p rows x @p cols finite observations.
 *  @param rows Rows (at least two).  @param cols Columns (at least one).
 *  @param partition Called for k = 2..max_clusters on the observations, then on each reference
 *         sample.  @param user Passed to @p partition.
 *  @param options Controls.  @param out Receives the table.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gap statistic: invalid observations,
 *          partitioner or simulation controls", "gap statistic: partition size does not match
 *          observations"); DATAMUNGE_DOMAIN_ERROR ("gap statistic: partition must contain the
 *          requested number of nonempty clusters", "gap statistic: within-cluster dispersion must
 *          be positive", "gap statistic: observations have zero dispersion");
 *          DATAMUNGE_RUNTIME_ERROR ("gap statistic: reference principal axes did not converge");
 *          DATAMUNGE_OVERFLOW ("gap statistic: sampled feature exceeds finite double range"); the
 *          partitioner's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gap_statistic(const double* observations, size_t rows, size_t cols,
                                                               datamunge_stats_GapPartitioner partition, void* user,
                                                               const datamunge_stats_GapStatisticOptions* options,
                                                               datamunge_stats_GapStatisticResult* out);

/** @brief Gap statistic with k-means partitions (translated and scaled like the dispersions).
 *  @param clustering K-means controls (n_init, max_iterations positive; tolerance finite > 0).
 *  @return As datamunge_stats_gap_statistic(), plus DATAMUNGE_INVALID_ARGUMENT ("gap statistic:
 *          invalid k-means controls") and the k-means errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gap_statistic_kmeans(const double* observations, size_t rows,
                                                                      size_t cols,
                                                                      const datamunge_stats_GapStatisticOptions* options,
                                                                      const datamunge_stats_KMeansOptions* clustering,
                                                                      datamunge_stats_GapStatisticResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GAP_STATISTIC_H */
