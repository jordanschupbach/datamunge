/** @file clustering_diagnostics.h
 *  @brief Agreement scores, class composition and plots for fitted clusterings.
 *
 *  C++: datamunge/stats/clustering_diagnostics.hpp adapts the DataFrame and model types.
 */
#ifndef DATAMUNGE_STATS_CLUSTERING_DIAGNOSTICS_H
#define DATAMUNGE_STATS_CLUSTERING_DIAGNOSTICS_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/agglomerative_clustering.h>

DATAMUNGE_C_BEGIN

/** @brief Agreement with reference classes, with explicit coverage for noise-labelled observations.
 *  @see datamunge_stats_cluster_agreement() for an example.
 */
typedef struct datamunge_stats_ClusterAgreement {
  size_t observations; /**< Number of aligned observations. */
  size_t clusters;     /**< Number of distinct nonnegative cluster IDs. */
  size_t noise;        /**< Number of observations labelled -1. */
  double coverage;     /**< Fraction of observations with nonnegative labels. */
  double purity;       /**< Assigned-cluster majority counts divided by assigned observations, or NaN if none. */
  double adjusted_rand; /**< Adjusted Rand index of all rows, including noise as one category. */
} datamunge_stats_ClusterAgreement;

/** @brief Measures how a fitted partition matches reference classes.
 *
 *  Empty strings are classes. Labels need not be contiguous. The score uses
 *  all rows for pair counts, giving an adjusted Rand index of one for matching
 *  degenerate partitions. Purity uses assigned observations only.
 *
 *  @param labels Borrowed nonnegative cluster IDs or -1 for noise, one per observation.
 *  @param label_count Length of labels, greater than zero.
 *  @param truth Borrowed reference class names.
 *  @param truth_count Length of truth, equal to label_count.
 *  @param out Receives the scores on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid arrays or labels, or DATAMUNGE_NO_MEMORY.
 *
 *  @par Example
 *  @code
 *  const int labels[] = {7, 7, 9, 9};
 *  const datamunge_text truth[] = {{"a", 1}, {"a", 1}, {"b", 1}, {"b", 1}};
 *  datamunge_stats_ClusterAgreement out;
 *  datamunge_stats_cluster_agreement(labels, 4, truth, 4, &out); // purity and adjusted_rand are 1
 *  @endcode
 *  @par References
 *  - Hubert and Arabie (1985), Comparing partitions. doi:10.1007/BF01908075
 *  @see datamunge_stats_cluster_composition()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_agreement(const int* labels, size_t label_count,
    const datamunge_text* truth, size_t truth_count, datamunge_stats_ClusterAgreement* out);

/** @brief Class composition of a cluster or the noise category.
 *  @see datamunge_stats_cluster_composition() for an example.
 */
typedef struct datamunge_stats_ClusterCompositionRow {
  int cluster;                  /**< Cluster ID, or -1 for noise. */
  size_t size;                  /**< Number of observations with that ID. */
  datamunge_text majority_class; /**< Borrowed view of the most frequent class name. */
  size_t majority_count;        /**< Count of rows in the majority class. */
  double purity;                /**< Majority count divided by size. */
} datamunge_stats_ClusterCompositionRow;

/** @brief Computes one row per observed cluster, ordered by increasing cluster ID.
 *
 *  Includes the noise category if present. Majority ties choose the first
 *  name in bytewise lexicographic order, including names with embedded zero bytes.
 *
 *  @param labels Borrowed nonnegative cluster IDs or -1 for noise.
 *  @param label_count Length of labels, greater than zero.
 *  @param truth Borrowed class names, which must outlive the result's text views.
 *  @param truth_count Length of truth, equal to label_count.
 *  @param out Receives the new row array on success. Free the array with datamunge_free().
 *  @param row_count Receives the length of the new array on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid arrays or labels, or DATAMUNGE_NO_MEMORY.
 *
 *  @par Example
 *  @code
 *  const int labels[] = {4, 4, -1};
 *  const datamunge_text truth[] = {{"b", 1}, {"a", 1}, {"b", 1}};
 *  datamunge_stats_ClusterCompositionRow* rows;
 *  size_t count;
 *  if (datamunge_stats_cluster_composition(labels, 3, truth, 3, &rows, &count) == DATAMUNGE_OK) {
 *    // count is 2, and rows[1].majority_class is "a".
 *    datamunge_free(rows);
 *  }
 *  @endcode
 *  @see datamunge_stats_cluster_agreement()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_composition(const int* labels, size_t label_count,
    const datamunge_text* truth, size_t truth_count, datamunge_stats_ClusterCompositionRow** out, size_t* row_count);

/** @brief Borrowed coordinates and assignments for a two-feature projection.
 *  @see datamunge_stats_plot_cluster_projection() for an example.
 */
typedef struct datamunge_stats_ClusterProjection {
  datamunge_cvec_f64 x;    /**< Finite horizontal coordinates. */
  datamunge_cvec_f64 y;    /**< Finite vertical coordinates. */
  datamunge_cvec_u8 x_valid; /**< Nonzero per present x coordinate, or an empty view when all are present. */
  datamunge_cvec_u8 y_valid; /**< Nonzero per present y coordinate, or an empty view when all are present. */
  const int* labels;      /**< Cluster ID per point, or -1 for noise. */
  size_t label_count;     /**< Length of labels, matching x and y. */
} datamunge_stats_ClusterProjection;

/** @brief Plots existing labels in ascending cluster order, with a grey series for noise.
 *  @param plot Destination builder. Previous layers may remain on a builder error.
 *  @param projection Nonempty aligned rows with no missing coordinates.
 *  @param title Displayed title.
 *  @param x_label Displayed horizontal feature name.
 *  @param y_label Displayed vertical feature name.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid rows or plot bounds,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, y[] = {2, 3};
 *  const int labels[] = {-1, 4};
 *  const datamunge_stats_ClusterProjection view = {
 *    datamunge_cvec_f64_of(x, 2), datamunge_cvec_f64_of(y, 2), {0}, {0}, labels, 2};
 *  datamunge_stats_plot_cluster_projection(builder, &view,
 *    datamunge_text_of("Projection"), datamunge_text_of("x"), datamunge_text_of("y"));
 *  @endcode
 *  @see datamunge_stats_cluster_composition()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cluster_projection(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_ClusterProjection* projection, datamunge_text title,
    datamunge_text x_label, datamunge_text y_label);

/** @brief Draws a complete fitted merge tree in traversal leaf order.
 *
 *  Leaf IDs are 0 through leaves - 1. Merge j joins two existing, distinct
 *  nodes to create node leaves + j. Each node except the root has one parent.
 *
 *  @param plot Destination builder. Previous layers may remain on a builder error.
 *  @param leaves Number of leaves, at least two.
 *  @param merges Borrowed merge history.
 *  @param merge_count Length of merges, equal to leaves - 1.
 *  @param title Displayed title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid tree geometry,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *
 *  @par Example
 *  @code
 *  const datamunge_stats_AgglomerativeClustering_Merge merges[] = {{0, 1, 1.5, 2}};
 *  datamunge_stats_plot_dendrogram(builder, 2, merges, 1, datamunge_text_of("Two leaves"));
 *  @endcode
 *  @see datamunge_stats_plot_cluster_projection()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dendrogram(datamunge_plot_PlotBuilder* plot, size_t leaves,
    const datamunge_stats_AgglomerativeClustering_Merge* merges, size_t merge_count, datamunge_text title);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_CLUSTERING_DIAGNOSTICS_H */
