/** @file dbscan.h
 *  @brief Density-based spatial clustering for numeric data.
 *
 *  C++: datamunge/stats/dbscan.hpp fits from a DataFrame and omits rows with null features.
 */
#ifndef DATAMUNGE_STATS_DBSCAN_H
#define DATAMUNGE_STATS_DBSCAN_H

#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Radius, density threshold and coordinate distance used by DBSCAN.
 *  @par Example
 *  @code
 *  const datamunge_stats_DBSCANOptions options = {0.5, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  @endcode
 */
typedef struct datamunge_stats_DBSCANOptions {
  double eps;                           /**< Inclusive radius in feature units. */
  size_t min_samples;                   /**< Minimum neighbourhood size, including the point itself. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan distance. */
} datamunge_stats_DBSCANOptions;

/** @brief Counts produced by a DBSCAN fit. See datamunge_stats_fit_dbscan() for an example. */
typedef struct datamunge_stats_DBSCANFit {
  size_t n_clusters; /**< Number of distinct clusters, excluding noise. */
  size_t n_noise;    /**< Number of rows assigned the noise label. */
} datamunge_stats_DBSCANFit;

/** @brief Checks the DBSCAN radius and minimum number of samples before fitting.
 *  @param options The radius must compare greater than zero or be NaN, and min_samples must be positive.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an invalid radius or threshold.
 *  @par Example
 *  @code
 *  const datamunge_stats_DBSCANOptions options = {0.5, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  const datamunge_status status = datamunge_stats_DBSCANOptions_validate(options); // DATAMUNGE_OK
 *  @endcode
 *  @see datamunge_stats_fit_dbscan()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DBSCANOptions_validate(datamunge_stats_DBSCANOptions options);

/** @brief Clusters numeric rows in the order supplied, assigning noise the label -1.
 *
 *  The first cluster to reach a shared border point claims it. Each row always
 *  counts itself. A NaN distance or radius does not connect separate rows.
 *  Pairwise neighbourhoods are stored in a packed bit matrix.
 *
 *  @param points Nonempty borrowed row-by-feature view of complete observations.
 *  @param options Radius, minimum samples and distance. Metric values other than Euclidean use Manhattan distance.
 *  @param labels Caller-owned buffer receiving one label per row (zero-based cluster ID or -1).
 *                The buffer must be separate from the points and count output.
 *  @param label_count Number of labels available in @p labels, at least points.rows.
 *  @param out Receives the cluster and noise counts. Both outputs change only on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid options, empty input, missing output or an
 *          insufficient label buffer, DATAMUNGE_LENGTH_ERROR when the row count exceeds INT_MAX or scratch
 *          sizes cannot be represented, or DATAMUNGE_NO_MEMORY when scratch allocation fails.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0.0, 0.25, 10.0};
 *  const datamunge_stats_DBSCANOptions options = {0.5, 2, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  int labels[3];
 *  datamunge_stats_DBSCANFit fit;
 *  datamunge_stats_fit_dbscan(datamunge_cmat_f64_of(x, 3, 1), options, labels, 3, &fit);
 *  // labels = {0, 0, -1}, fit.n_clusters = 1, fit.n_noise = 1
 *  @endcode
 *  @par References
 *  - M. Ester, H.-P. Kriegel, J. Sander and X. Xu (1996). A density-based algorithm for discovering
 *    clusters in large spatial databases with noise. KDD, 226–231.
 *  @see datamunge_stats_DBSCANOptions_validate()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_dbscan(datamunge_cmat_f64 points,
    datamunge_stats_DBSCANOptions options, int* labels, size_t label_count, datamunge_stats_DBSCANFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DBSCAN_H */
