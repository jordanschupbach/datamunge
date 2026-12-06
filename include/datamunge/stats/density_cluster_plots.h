/** @file density_cluster_plots.h
 *  @brief Numeric diagnostics and figures for DBSCAN and HDBSCAN.
 *
 *  C++: datamunge/stats/density_cluster_plots.hpp wraps these operations.
 */
#ifndef DATAMUNGE_STATS_DENSITY_CLUSTER_PLOTS_H
#define DATAMUNGE_STATS_DENSITY_CLUSTER_PLOTS_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/hdbscan.h>

DATAMUNGE_C_BEGIN

/** @brief Returns the Euclidean distance to each row's k-th nearest other row.
 *  @param points Borrowed row-by-feature matrix. NaN distances sort after other distances.
 *  @param k Neighbour rank, from 1 to points.rows - 1.
 *  @param out Writes one distance per row into a distinct caller-owned view.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid k or buffers, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 3, 10};
 *  double d[4];
 *  datamunge_stats_k_distances(datamunge_cmat_f64_of(x, 4, 1), 1, datamunge_vec_f64_of(d, 4));
 *  // d = {1, 1, 2, 7}
 *  @endcode
 *  @see datamunge_stats_plot_k_distance()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_k_distances(datamunge_cmat_f64 points, size_t k, datamunge_vec_f64 out);

/** @brief Draws sorted k-neighbour distances with the knee below the endpoint chord.
 *  @param plot Destination builder. Layers may remain on failure.
 *  @param points Borrowed row-by-feature matrix of at least three rows.
 *  @param k Neighbour rank as in datamunge_stats_k_distances().
 *  @param eps Optional radius to draw, or NULL to omit the line.
 *  @return The same status as datamunge_stats_k_distances(), or a builder error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 0.1, 0.2, 0.3, 5}, eps = 0.15;
 *  datamunge_stats_plot_k_distance(builder, datamunge_cmat_f64_of(x, 5, 1), 1, &eps);
 *  // The subtitle is "knee at 0.1 (rank 4 of 5)".
 *  @endcode
 *  @see datamunge_stats_k_distances(), datamunge_stats_dbscan_point_types()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_k_distance(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 points, size_t k, const double* eps);

/** @brief Local density role of an observation. */
typedef enum datamunge_stats_DensityPointType {
  DATAMUNGE_STATS_DENSITY_CORE = 0,   /**< At least min_samples neighbours inside the inclusive radius. */
  DATAMUNGE_STATS_DENSITY_BORDER = 1, /**< Non-core point within the radius of a core point. */
  DATAMUNGE_STATS_DENSITY_NOISE = 2   /**< Outside core neighbourhoods. */
} datamunge_stats_DensityPointType;

/** @brief Classifies all rows by their Euclidean neighbourhoods.
 *  @param points Borrowed row-by-feature matrix. A row counts itself if its self-distance is within eps.
 *  @param eps Positive inclusive radius.
 *  @param min_samples Positive core threshold.
 *  @param out Output array, with one slot per row. May be NULL if there are no rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid options or buffers, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 0.1, 0.2, 2};
 *  datamunge_stats_DensityPointType types[4];
 *  datamunge_stats_dbscan_point_types(datamunge_cmat_f64_of(x, 4, 1), 0.15, 3, types);
 *  // Border, core, border, noise.
 *  @endcode
 *  @see datamunge_stats_fit_dbscan(), datamunge_stats_plot_dbscan_point_types()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_dbscan_point_types(datamunge_cmat_f64 points, double eps,
    size_t min_samples, datamunge_stats_DensityPointType* out);

/** @brief Inputs to the role plot, borrowing the aligned coordinate, label and type arrays.
 *  @see datamunge_stats_plot_dbscan_point_types() for an example.
 */
typedef struct datamunge_stats_DensityPlotSample {
  datamunge_cvec_f64 x;                    /**< Horizontal coordinates. */
  datamunge_cvec_f64 y;                    /**< Vertical coordinates. */
  const int* labels;                       /**< One cluster ID (or -1 for noise) per row. */
  size_t label_count;                      /**< Label array size. */
  const datamunge_stats_DensityPointType* types; /**< One density role per row. */
  size_t type_count;                       /**< Role array size. */
} datamunge_stats_DensityPlotSample;

/** @brief Draws core and border points by cluster and circles of radius eps around non-core points.
 *  @param plot Destination builder. Layers may remain on failure.
 *  @param sample Nonempty aligned coordinates, labels and roles.
 *  @param eps Radius of the plotted circles.
 *  @param min_samples Core threshold shown in the subtitle.
 *  @param x_label Horizontal axis label.
 *  @param y_label Vertical axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched input or noise with a cluster label,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, y[] = {0, 0};
 *  const int labels[] = {0, -1};
 *  const datamunge_stats_DensityPointType types[] = {DATAMUNGE_STATS_DENSITY_CORE, DATAMUNGE_STATS_DENSITY_NOISE};
 *  const datamunge_stats_DensityPlotSample sample = {
 *    datamunge_cvec_f64_of(x, 2), datamunge_cvec_f64_of(y, 2), labels, 2, types, 2};
 *  datamunge_stats_plot_dbscan_point_types(builder, &sample, 0.5, 1, datamunge_text_of("x"), datamunge_text_of("y"));
 *  @endcode
 *  @see datamunge_stats_dbscan_point_types()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dbscan_point_types(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DensityPlotSample* sample, double eps, size_t min_samples,
    datamunge_text x_label, datamunge_text y_label);

/** @brief Caller-owned outputs of a walk over the mutual-reachability spanning tree.
 *  @see datamunge_stats_mst_reachability() for an example.
 */
typedef struct datamunge_stats_MstReachability {
  datamunge_vec_sz order;     /**< Visited input indices. */
  datamunge_vec_f64 distance; /**< Infinity for the first row, followed by incoming edge weights. */
} datamunge_stats_MstReachability;

/** @brief Visits the points from point zero, choosing the lightest edge (then smallest index).
 *  @param fit HDBSCAN fit with n points and n - 1 spanning-tree edges.
 *  @param out Two separate caller-owned views with room for n elements each. Output may be partly written on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid tree or output, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_HdbscanMstEdge edge = {0, 1, 0.25};
 *  datamunge_stats_HdbscanFit fit = {0};
 *  fit.n = 2; fit.minimum_spanning_tree = &edge; fit.mst_count = 1;
 *  size_t order[2]; double distance[2];
 *  datamunge_stats_mst_reachability(&fit, (datamunge_stats_MstReachability){
 *    datamunge_vec_sz_of(order, 2), datamunge_vec_f64_of(distance, 2)});
 *  // order = {0, 1}, distance = {infinity, 0.25}.
 *  @endcode
 *  @see datamunge_stats_plot_mst_reachability()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mst_reachability(const datamunge_stats_HdbscanFit* fit,
    datamunge_stats_MstReachability out);

/** @brief Draws birth, membership, and selection of clusters as bands in decreasing plot y.
 *  @param plot Destination builder. Layers may remain on failure.
 *  @param fit Nonempty condensed HDBSCAN hierarchy.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty or cyclic hierarchy,
 *          DATAMUNGE_OUT_OF_RANGE for a missing referenced cluster, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_condensed_tree(builder, &fit); // fit from datamunge_stats_fit_hdbscan()
 *  @endcode
 *  @see datamunge_stats_fit_hdbscan()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_condensed_tree(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_HdbscanFit* fit);

/** @brief Plots outgoing spanning-tree weights as bars coloured by the visited labels.
 *  @param plot Destination builder. Layers may remain on failure.
 *  @param fit HDBSCAN fit with labels and a spanning tree.
 *  @return As datamunge_stats_mst_reachability(), or a builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_mst_reachability(builder, &fit); // fit from datamunge_stats_fit_hdbscan()
 *  @endcode
 *  @see datamunge_stats_mst_reachability()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mst_reachability(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_HdbscanFit* fit);

DATAMUNGE_C_END
#endif
