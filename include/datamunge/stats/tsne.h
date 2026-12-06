/** @file tsne.h
 *  @brief Dense t-SNE with calibrated affinities, loss sampling and embedding snapshots.
 *  C++: datamunge/stats/tsne.hpp.
 */
#ifndef DATAMUNGE_STATS_TSNE_H
#define DATAMUNGE_STATS_TSNE_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Controls for dense t-SNE on complete, unscaled observations.
 *  @par Example
 *  @code
 *  const datamunge_stats_TSNEOptions options = {
 *      2, 30, 1000, 200, 12, 250, .5, .8, 250,
 *      DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42, 0, NULL, 0};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_TSNEOptions {
  size_t n_components; /**< Number of output axes, from 1 through 64. */
  double perplexity; /**< Positive target below the number of complete rows. */
  size_t max_iterations; /**< Number of updates, from zero through 100000. */
  double learning_rate; /**< Positive step multiplier. */
  double early_exaggeration; /**< Positive multiplier for early joint affinities. */
  size_t early_exaggeration_iterations; /**< Number of initial updates using the multiplier. */
  double initial_momentum; /**< Initial fraction of the previous update, in [0, 1). */
  double final_momentum; /**< Later fraction of the previous update, in [0, 1). */
  size_t momentum_switch_iteration; /**< Zero-based update index at which final momentum starts. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan input distance. */
  uint64_t seed; /**< MT19937-64 seed for the polar normal coordinate initialization. */
  size_t trace_every; /**< KL sampling interval. Zero disables loss sampling. */
  const size_t* snapshot_iterations; /**< Borrowed step counts. Zero designates the initialized embedding. */
  size_t snapshot_count; /**< Number of entries in snapshot_iterations. */
} datamunge_stats_TSNEOptions;

/** @brief Owned embedding, affinity matrices and optional optimization trace.
 *  @par Example
 *  @code
 *  datamunge_stats_TSNEFit fit = {0};
 *  datamunge_stats_TSNEFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_TSNEFit {
  size_t observations; /**< Number of complete rows. */
  size_t n_components; /**< Number of embedding coordinates per row. */
  size_t* kept_rows; /**< Original row indices, in fitted order. */
  double* achieved_perplexity; /**< Result of each row's bandwidth search. */
  double* conditional_probabilities; /**< Row-major directed n-by-n affinities with zero diagonal. */
  double* joint_probabilities; /**< Row-major symmetric n-by-n affinities with zero diagonal, without exaggeration. */
  double* embedding; /**< Row-major observations by n_components coordinates. */
  size_t phase_change; /**< Number of early exaggeration updates. */
  size_t trace_count; /**< Number of sampled loss values. */
  size_t* trace_iterations; /**< Sampled step counts in ascending order. */
  double* loss; /**< KL(P||Q) without exaggeration, parallel to trace_iterations. */
  size_t snapshot_count; /**< Number of distinct requested steps in the fitted range. */
  size_t* snapshot_iterations; /**< Fitted snapshot steps in ascending order. */
  double** snapshots; /**< Owned row-major coordinates from each snapshot, shaped like embedding. */
} datamunge_stats_TSNEFit;

/** @brief Releases the arrays owned by a fit and resets its fields.
 *  @param fit A zero-initialized or library-created fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_TSNEFit fit = {0};
 *  datamunge_stats_TSNEFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_TSNEFit_clear(datamunge_stats_TSNEFit* fit);

/** @brief Checks resource ceilings and model controls before loading features.
 *  @param features Number of selected feature columns.
 *  @param nrows Number of observations before excluding nulls.
 *  @param options Required controls for calibration, descent and sampling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code
 *  const datamunge_stats_TSNEOptions options = {
 *      2, 2, 100, 200, 12, 25, .5, .8, 25,
 *      DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42, 0, NULL, 0};
 *  datamunge_stats_tsne_check(1, 4, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_tsne_check(size_t features, size_t nrows,
    const datamunge_stats_TSNEOptions* options);

/** @brief Fits dense t-SNE using exact affinities and momentum descent.
 *  Drops null rows in order and rejects nonfinite retained features. Limits are
 *  2000 input rows, 1000 selected features, 64 output axes and 100000 updates.
 *  Loss sampling includes the initial and final steps when enabled. Snapshots
 *  use distinct requested steps in [0, max_iterations] in ascending order.
 *  Uses seeded Gaussian initialization and a fixed learning rate with no adaptive gains.
 *  @param values Borrowed array of numerical feature columns of length nrows.
 *  @param valid Optional validity arrays. NULL or an individual NULL entry means no nulls.
 *  @param features Number of selected feature columns.
 *  @param nrows Number of input rows.
 *  @param options Required fitting and trace settings.
 *  @param out Receives an owned fit on success or a zero fit on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 3, 7};
 *  const double* columns[] = {x};
 *  const datamunge_stats_TSNEOptions options = {
 *      2, 2, 100, 200, 12, 25, .5, .8, 25,
 *      DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42, 10, NULL, 0};
 *  datamunge_stats_TSNEFit fit = {0};
 *  if (datamunge_stats_fit_tsne(columns, NULL, 1, 4, &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu\n", fit.trace_count); // 11
 *  datamunge_stats_TSNEFit_clear(&fit);
 *  @endcode
 *  @par References
 *  L. van der Maaten and G. Hinton (2008). Visualizing Data using t-SNE.
 *  Journal of Machine Learning Research 9, 2579–2605.
 *  https://www.jmlr.org/papers/v9/vandermaaten08a.html
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_tsne(const double* const* values,
    const uint8_t* const* valid, size_t features, size_t nrows, const datamunge_stats_TSNEOptions* options,
    datamunge_stats_TSNEFit* out);

/** @brief Plots two embedded coordinates, optionally colored by sorted label.
 *  @param plot Destination builder, which copies the scene data.
 *  @param embedding Borrowed coordinate matrix.
 *  @param dimension_x Zero-based horizontal coordinate.
 *  @param dimension_y Zero-based vertical coordinate.
 *  @param labels One per row, or NULL for a single series.
 *  @param label_count Number of labels, or zero if labels is NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double xy[] = {0, 1, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_tsne_plot_embedding(&builder, datamunge_cmat_f64_of(xy, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_tsne_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count);

DATAMUNGE_C_END
#endif
