/** @file umap.h
 *  @brief Dense UMAP with smooth k-NN affinities and seeded optimization.
 *  C++: datamunge/stats/umap.hpp.
 */
#ifndef DATAMUNGE_STATS_UMAP_H
#define DATAMUNGE_STATS_UMAP_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Controls for the dense UMAP fit on complete, unscaled observations.
 *  @par Example
 *  @code
 *  const datamunge_stats_UMAPOptions options = {
 *      2, 15, .1, 500, 1, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_UMAPOptions {
  size_t n_components; /**< Number of output axes, from 1 through 64. */
  size_t n_neighbors; /**< Number of neighbors excluding self, from 2 through complete rows minus one. */
  double min_dist; /**< Positive compatibility parameter. The fixed similarity curve is independent of it. */
  size_t max_iterations; /**< Number of epochs, from 1 through 100000. */
  double learning_rate; /**< Positive initial step multiplier, decayed linearly. */
  double negative_sample_rate; /**< Samples per attractive edge, rounded to an integer from 0 through 1000. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan input distance. */
  uint64_t seed; /**< MT19937-64 seed shared by initialization and negative samples. */
} datamunge_stats_UMAPOptions;

/** @brief Owned smooth k-NN parameters, memberships and embedding.
 *  @par Example
 *  @code
 *  datamunge_stats_UMAPFit fit = {0};
 *  datamunge_stats_UMAPFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_UMAPFit {
  size_t observations; /**< Count of complete rows. */
  size_t n_components; /**< Number of output axes. */
  size_t* kept_rows; /**< Original indices in fitted order. */
  double* rhos; /**< Distance to each fitted row's nearest other observation. */
  double* sigmas; /**< Per-row smooth k-NN bandwidth, floored at 1e-6. */
  double* directed_memberships; /**< Row-major n-by-n directed affinities with zero diagonal. */
  double* fuzzy_memberships; /**< Row-major n-by-n fuzzy union with zero diagonal. */
  double* embedding; /**< Row-major observations by n_components coordinates. */
} datamunge_stats_UMAPFit;

/** @brief Releases the arrays owned by a fit and resets its fields.
 *  @param fit A zero-initialized or library-created fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_UMAPFit fit = {0};
 *  datamunge_stats_UMAPFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_UMAPFit_clear(datamunge_stats_UMAPFit* fit);

/** @brief Checks resource ceilings and model controls before loading features.
 *  @param features Number of selected numerical features.
 *  @param nrows Number of observations before dropping nulls.
 *  @param options Required model controls.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  const datamunge_stats_UMAPOptions options = {
 *      2, 2, .1, 10, 1, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  datamunge_stats_umap_check(1, 4, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_umap_check(size_t features, size_t nrows,
    const datamunge_stats_UMAPOptions* options);

/** @brief Fits dense UMAP with a probabilistic union and negative sampling.
 *  Drops null rows in input order and rejects nonfinite retained values.
 *  Limits are 2000 input rows, 1000 selected features, 64 dimensions and 100000 epochs.
 *  Calibrates directed membership sums toward log2(n_neighbors), retaining the
 *  achieved weights when ties or the search limit prevent the target. Uses
 *  the fixed similarity 1/(1 + squared distance) and processes each edge
 *  above 1e-4 once per epoch in retained-row order.
 *  @param values Borrowed array of per-feature arrays of length nrows.
 *  @param valid Optional per-feature validity bytes. NULL or a NULL entry means all rows are valid.
 *  @param features Number of selected feature columns.
 *  @param nrows Number of input rows.
 *  @param options Required neighborhood and optimization controls.
 *  @param out Receives an owned fit or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 3, 7};
 *  const double* columns[] = {x};
 *  const datamunge_stats_UMAPOptions options = {
 *      2, 2, .1, 10, 1, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  datamunge_stats_UMAPFit fit = {0};
 *  if (datamunge_stats_fit_umap(columns, NULL, 1, 4, &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu\n", fit.observations); // 4
 *  datamunge_stats_UMAPFit_clear(&fit);
 *  @endcode
 *  @par References
 *  L. McInnes, J. Healy and J. Melville (2018).
 *  UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.
 *  https://arxiv.org/abs/1802.03426
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_umap(const double* const* values, const uint8_t* const* valid,
    size_t features, size_t nrows, const datamunge_stats_UMAPOptions* options, datamunge_stats_UMAPFit* out);

/** @brief Plots two embedding coordinates, optionally coloring points by sorted label.
 *  @param plot Destination builder, which copies the scene data.
 *  @param embedding Borrowed fitted coordinates.
 *  @param dimension_x Zero-based horizontal axis.
 *  @param dimension_y Zero-based vertical axis.
 *  @param labels One label per row, or NULL for a single series.
 *  @param label_count Number of labels, or zero if labels is NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double xy[] = {0, 1, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_umap_plot_embedding(&builder, datamunge_cmat_f64_of(xy, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_umap_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count);

DATAMUNGE_C_END
#endif
