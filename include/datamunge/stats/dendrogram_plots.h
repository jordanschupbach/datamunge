/** @file dendrogram_plots.h
 *  @brief Dendrogram calculations and clustered heatmaps for agglomerative merge histories.
 *
 *  C++: datamunge/stats/dendrogram_plots.hpp adapts C++ vectors and plot builders.
 */
#ifndef DATAMUNGE_STATS_DENDROGRAM_PLOTS_H
#define DATAMUNGE_STATS_DENDROGRAM_PLOTS_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/agglomerative_clustering.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed, complete binary merge tree. See datamunge_stats_dendrogram_order() for an example. */
typedef struct datamunge_stats_MergeHistory {
  const datamunge_stats_AgglomerativeClustering_Merge* merges; /**< Merge t creates node leaves + t. */
  size_t count;  /**< Number of merges, leaves minus one. */
  size_t leaves; /**< Number of leaves (IDs 0 through leaves minus one). */
} datamunge_stats_MergeHistory;

/** @brief Visits cluster_a before cluster_b, starting from the root of the tree.
 *  @param tree Borrowed merge history, with at least two leaves.
 *  @param out Caller-owned view with room for every leaf index.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_stats_AgglomerativeClustering_Merge m[] = {{2, 0, 1, 2}, {1, 3, 4, 3}};
 *  size_t leaves[3];
 *  datamunge_stats_dendrogram_order((datamunge_stats_MergeHistory){m, 2, 3}, datamunge_vec_sz_of(leaves, 3));
 *  // leaves = {1, 2, 0}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_dendrogram_order(datamunge_stats_MergeHistory tree,
    datamunge_vec_sz out);

/** @brief The direction branches grow from the leaves. */
typedef enum datamunge_stats_DendrogramSide {
  DATAMUNGE_STATS_DENDROGRAM_LEFT = 0,   /**< Leaves along y, growing toward smaller x. */
  DATAMUNGE_STATS_DENDROGRAM_TOP = 1,    /**< Leaves along x, growing toward larger y. */
  DATAMUNGE_STATS_DENDROGRAM_BOTTOM = 2, /**< Leaves along x, growing toward smaller y. */
  DATAMUNGE_STATS_DENDROGRAM_RIGHT = 3   /**< Leaves along y, growing toward larger x. */
} datamunge_stats_DendrogramSide;

/** @brief Location and styling of dendrogram segments. */
typedef struct datamunge_stats_DendrogramStyle {
  datamunge_stats_DendrogramSide side; /**< Where branches grow relative to the leaves. */
  double base;                        /**< Fixed coordinate of the leaves across the tree. */
  double depth;                       /**< Positive extent of the tallest merge from base. */
  datamunge_plot_RGB color;           /**< Default branch colour. */
  double width;                       /**< Branch stroke width. */
} datamunge_stats_DendrogramStyle;

/** @brief Adds one series of dendrogram segments for each colour, in first appearance order.
 *  @param plot Destination builder. A builder error can leave some series drawn.
 *  @param tree Borrowed merge history.
 *  @param style Position, growth direction, colour and stroke width.
 *  @param colors Optional borrowed per-merge colours, or NULL if color_count is zero.
 *  @param color_count Number of colours, either zero or tree.count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  const datamunge_stats_DendrogramStyle style = {DATAMUNGE_STATS_DENDROGRAM_TOP, 0, 2, {51, 65, 85, 1}, 1.2};
 *  datamunge_stats_add_dendrogram(builder, tree, style, NULL, 0); // builder and tree from the setup
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_add_dendrogram(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_MergeHistory tree, datamunge_stats_DendrogramStyle style,
    const datamunge_plot_RGB* colors, size_t color_count);

/** @brief Cuts the tree and numbers the resulting clusters by their position in the leaf traversal.
 *  @param tree Borrowed merge history.
 *  @param k Number of clusters, from one to tree.leaves.
 *  @param out Caller-owned view receiving the label for each original input row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_stats_AgglomerativeClustering_Merge m[] = {{2, 0, 1, 2}, {1, 3, 4, 3}};
 *  size_t labels[3];
 *  datamunge_stats_cut_tree((datamunge_stats_MergeHistory){m, 2, 3}, 2, datamunge_vec_sz_of(labels, 3));
 *  // labels = {1, 0, 1}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_cut_tree(datamunge_stats_MergeHistory tree, size_t k,
    datamunge_vec_sz out);

/** @brief Draws a horizontal tree, with coloured clusters and the line where the tree was cut.
 *  @param plot Destination builder. A builder error can leave some series drawn.
 *  @param tree Borrowed merge history.
 *  @param k Clusters, from two to tree.leaves. For the singleton cut, the line is halfway to the first merge.
 *  @param labels Optional per-leaf names, in original input order.
 *  @param label_count Number of names, either zero or tree.leaves.
 *  @param cophenetic Optional correlation for the caption, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_dendrogram_cut(builder, tree, 2, NULL, 0, NULL); // builder and tree from the setup
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dendrogram_cut(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_MergeHistory tree, size_t k, const datamunge_text* labels, size_t label_count,
    const double* cophenetic);

/** @brief Swaps children whose mean reference positions are in reverse order.
 *  @param tree Borrowed merge history, whose topology and heights are preserved.
 *  @param reference A permutation of original leaf IDs.
 *  @param out Caller-owned array for the rotated history. May be exactly tree.merges for in-place rotation.
 *  @param capacity Number of slots available in out.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const size_t reference[] = {2, 0, 1};
 *  datamunge_stats_AgglomerativeClustering_Merge rotated[2];
 *  datamunge_stats_rotate_to_match(tree, datamunge_cvec_sz_of(reference, 3), rotated, 2);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_rotate_to_match(datamunge_stats_MergeHistory tree,
    datamunge_cvec_sz reference, datamunge_stats_AgglomerativeClustering_Merge* out, size_t capacity);

/** @brief Distance between two leaf orders, divided by the distance for completely reversed orders.
 *  @param a First borrowed merge history.
 *  @param b Second borrowed merge history over the same leaves.
 *  @param out Receives the entanglement, from zero to one.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double entanglement;
 *  datamunge_stats_entanglement(tree, tree, &entanglement); // zero for identical orders
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_entanglement(datamunge_stats_MergeHistory a,
    datamunge_stats_MergeHistory b, double* out);

/** @brief Titles, optional leaf names and reference cut for a tanglegram. */
typedef struct datamunge_stats_TanglegramOptions {
  const datamunge_text* labels; /**< Optional names, in original leaf order. */
  size_t label_count;           /**< Number of names, zero or the number of leaves. */
  datamunge_text left_title;    /**< Title of the first tree. */
  datamunge_text right_title;   /**< Title of the second tree. */
  size_t k;                     /**< Number of clusters of the first tree used to colour the joins. */
} datamunge_stats_TanglegramOptions;

/** @brief Draws two trees face to face, rotating the second to follow the first leaf order.
 *  @param plot Destination builder. A builder error can leave some series drawn.
 *  @param a First borrowed merge history.
 *  @param b Second borrowed merge history over the same leaves.
 *  @param options Borrowed titles, optional names and cluster count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  const datamunge_stats_TanglegramOptions options = {NULL, 0, {"left", 4}, {"right", 5}, 1};
 *  datamunge_stats_plot_tanglegram(builder, tree, tree, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tanglegram(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_MergeHistory a, datamunge_stats_MergeHistory b, const datamunge_stats_TanglegramOptions* options);

/** @brief Correlates Euclidean distances with the merge height where each pair first joins.
 *  @param points Borrowed row-by-feature matrix, with at least three rows.
 *  @param tree Borrowed merge history of the same rows.
 *  @param out Receives the Pearson correlation, or zero if either distance array has zero variance.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 10};
 *  const datamunge_stats_AgglomerativeClustering_Merge m[] = {{0, 1, 1, 2}, {2, 3, 9.5, 3}};
 *  double correlation;
 *  datamunge_stats_cophenetic_correlation(datamunge_cmat_f64_of(x, 3, 1),
 *    (datamunge_stats_MergeHistory){m, 2, 3}, &correlation); // approximately 0.99485
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_cophenetic_correlation(datamunge_cmat_f64 points,
    datamunge_stats_MergeHistory tree, double* out);

/** @brief Fits the Euclidean agglomerative merge history of a nonempty feature matrix.
 *  @param points Borrowed row-by-feature matrix, with at least two rows and one column.
 *  @param linkage Distance-update rule.
 *  @param out Caller-owned merge buffer with at least points.rows - 1 slots.
 *  @param capacity Number of slots available in out.
 *  @return As datamunge_stats_fit_agglomerative_clustering().
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 10};
 *  datamunge_stats_AgglomerativeClustering_Merge m[2];
 *  datamunge_stats_merge_history(datamunge_cmat_f64_of(x, 3, 1), DATAMUNGE_STATS_LINKAGE_AVERAGE, m, 2);
 *  // m[0].distance is 1 and m[1].distance is 9.5.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_merge_history(datamunge_cmat_f64 points,
    datamunge_stats_LinkageCriterion linkage, datamunge_stats_AgglomerativeClustering_Merge* out, size_t capacity);

/** @brief Borrowed titles and controls for the clustered heatmap. */
typedef struct datamunge_stats_ClusteredHeatmapOptions {
  datamunge_stats_LinkageCriterion linkage; /**< Rule for both row and column fits. */
  bool standardize_columns;                 /**< Standardize columns by sample standard deviation when true. */
  datamunge_text title;                     /**< Plot title. */
  datamunge_text color_bar_label;           /**< Colour-bar title. */
} datamunge_stats_ClusteredHeatmapOptions;

/** @brief Reorders rows and columns by agglomerative clustering and adds their dendrograms to a heatmap.
 *  @param plot Destination builder. A builder error can leave some series drawn.
 *  @param values Borrowed matrix, at least two rows by two columns.
 *  @param row_labels Borrowed row names in the original order.
 *  @param row_count Number of names in row_labels.
 *  @param col_labels Borrowed column names in the original order.
 *  @param col_count Number of names in col_labels.
 *  @param options Borrowed fit, standardization and title settings.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed inputs or a constant column when standardizing,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  const double z[] = {1, 2, 1.1, 2.2, 5, 1};
 *  const datamunge_text r[] = {{"a", 1}, {"b", 1}, {"c", 1}}, c[] = {{"x", 1}, {"y", 1}};
 *  const datamunge_stats_ClusteredHeatmapOptions options = {
 *    DATAMUNGE_STATS_LINKAGE_AVERAGE, true, {"Heatmap", 7}, {"z-score", 7}};
 *  datamunge_stats_plot_clustered_heatmap(builder, datamunge_cmat_f64_of(z, 3, 2), r, 3, c, 2, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_clustered_heatmap(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 values, const datamunge_text* row_labels, size_t row_count, const datamunge_text* col_labels,
    size_t col_count, const datamunge_stats_ClusteredHeatmapOptions* options);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_DENDROGRAM_PLOTS_H */
