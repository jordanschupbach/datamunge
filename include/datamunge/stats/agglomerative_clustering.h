/** @file agglomerative_clustering.h
 *  @brief Bottom-up hierarchical clustering and cuts of the fitted merge tree.
 *
 *  C++: datamunge/stats/agglomerative_clustering.hpp adapts numeric DataFrame columns.
 */
#ifndef DATAMUNGE_STATS_AGGLOMERATIVE_CLUSTERING_H
#define DATAMUNGE_STATS_AGGLOMERATIVE_CLUSTERING_H

#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Linkage rule for updating distances after a merge. */
typedef enum datamunge_stats_LinkageCriterion {
  DATAMUNGE_STATS_LINKAGE_SINGLE = 0,   /**< Least distance between members of the two clusters. */
  DATAMUNGE_STATS_LINKAGE_COMPLETE = 1, /**< Greatest distance between members. */
  DATAMUNGE_STATS_LINKAGE_AVERAGE = 2,  /**< Average distance across pairs of members. */
  DATAMUNGE_STATS_LINKAGE_WARD = 3,     /**< Uses squared Euclidean distances internally. */
  DATAMUNGE_STATS_LINKAGE_UNKNOWN = 4   /**< Legacy fallback, updating distances to zero. */
} datamunge_stats_LinkageCriterion;

/** @brief Fit and initial cut settings. See datamunge_stats_fit_agglomerative_clustering() for an example. */
typedef struct datamunge_stats_AgglomerativeClusteringOptions {
  size_t n_clusters;                         /**< Number of clusters at the initial cut. */
  datamunge_stats_LinkageCriterion linkage;  /**< Linkage rule. */
  datamunge_stats_DistanceMetric metric;      /**< Euclidean or Manhattan; Ward requires Euclidean. */
} datamunge_stats_AgglomerativeClusteringOptions;

/** @brief One merge in an agglomerative tree, independent of how it was fitted.
 *  @see datamunge_stats_AgglomerativeClustering_cut() for an example.
 */
typedef struct datamunge_stats_AgglomerativeClustering_Merge {
  size_t cluster_a; /**< First child, visited before cluster_b. */
  size_t cluster_b; /**< Second child. */
  double distance;  /**< Reported linkage height at this merge. */
  size_t size;      /**< Number of observations in the result. */
} datamunge_stats_AgglomerativeClustering_Merge;

/** @brief Validates linkage and metric compatibility independently of the training data.
 *  @param options Fit settings. The cluster count is checked at fit time.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for Ward with a non-Euclidean metric.
 *  @par Example
 *  @code
 *  const datamunge_stats_AgglomerativeClusteringOptions options = {
 *    2, DATAMUNGE_STATS_LINKAGE_WARD, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  const datamunge_status status = datamunge_stats_AgglomerativeClusteringOptions_validate(options); // DATAMUNGE_OK
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AgglomerativeClusteringOptions_validate(
    datamunge_stats_AgglomerativeClusteringOptions options);

/** @brief Builds the complete hierarchical merge history and assigns labels at the requested cut.
 *
 *  Original rows have IDs 0 through points.rows - 1, and merge j creates ID points.rows + j.
 *  Equal distances select the least pair of IDs in lexicographic order. Ward reports the square
 *  root of the merged distance, so half its square is the within-cluster sum-of-squares increase.
 *  Cluster labels are assigned in order of first appearance.
 *
 *  @param points Borrowed row-by-feature view with at least two rows and one feature.
 *  @param options Fit and cut settings, with n_clusters between 1 and points.rows.
 *  @param merges Output buffer for the complete merge history, with at least points.rows - 1 slots.
 *                May receive some merges on failure.
 *  @param merge_count Capacity of merges.
 *  @param labels Distinct output view receiving one label per original row, on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid settings, buffers or no eligible
 *          pair, DATAMUNGE_LENGTH_ERROR for unrepresentable workspace dimensions, or DATAMUNGE_NO_MEMORY.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0, 2, 8, 10};
 *  const datamunge_stats_AgglomerativeClusteringOptions options = {
 *    2, DATAMUNGE_STATS_LINKAGE_WARD, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  datamunge_stats_AgglomerativeClustering_Merge merges[3];
 *  size_t labels[4];
 *  datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64_of(x, 4, 1), options,
 *    merges, 3, datamunge_vec_sz_of(labels, 4)); // labels = {0, 0, 1, 1}
 *  @endcode
 *  @par References
 *  - G. N. Lance and W. T. Williams (1967). A general theory of classificatory sorting strategies:
 *    1. Hierarchical systems. The Computer Journal 9(4), 373–380.
 *  @see datamunge_stats_AgglomerativeClustering_cut()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64 points,
    datamunge_stats_AgglomerativeClusteringOptions options, datamunge_stats_AgglomerativeClustering_Merge* merges,
    size_t merge_count, datamunge_vec_sz labels);

/** @brief Assigns contiguous labels at a chosen cluster count using a prefix of the fitted history.
 *  @param merges Borrowed merge history. Can be NULL when no merges are used.
 *  @param merge_count Number of available merges. At least observations - n_clusters are needed.
 *  @param observations Original number of leaves.
 *  @param n_clusters Number of clusters, between 1 and observations.
 *  @param labels Caller-owned view receiving one label per original row in row order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid count, history or output buffer,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable history dimensions, or DATAMUNGE_NO_MEMORY.
 *
 *  @par Example
 *  @code
 *  const datamunge_stats_AgglomerativeClustering_Merge merges[] = {{0, 2, 1, 2}};
 *  size_t labels[3];
 *  datamunge_stats_AgglomerativeClustering_cut(merges, 1, 3, 2, datamunge_vec_sz_of(labels, 3));
 *  // labels = {0, 1, 0}
 *  @endcode
 *  @see datamunge_stats_fit_agglomerative_clustering()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AgglomerativeClustering_cut(
    const datamunge_stats_AgglomerativeClustering_Merge* merges, size_t merge_count, size_t observations,
    size_t n_clusters, datamunge_vec_sz labels);

/** @brief Returns the lowercase display name of a linkage.
 *  @param linkage Linkage rule.
 *  @return Borrowed static string, or "unknown" for the fallback.
 *  @par Example
 *  @code
 *  const char* name = datamunge_stats_LinkageCriterion_name(DATAMUNGE_STATS_LINKAGE_WARD); // "ward"
 *  @endcode
 */
DATAMUNGE_C_API const char* datamunge_stats_LinkageCriterion_name(datamunge_stats_LinkageCriterion linkage);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_AGGLOMERATIVE_CLUSTERING_H */
