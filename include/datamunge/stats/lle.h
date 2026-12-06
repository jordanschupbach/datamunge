/** @file lle.h
 *  @brief Locally linear embedding and reconstruction diagnostics.
 *  C++: datamunge/stats/lle.hpp.
 */
#ifndef DATAMUNGE_STATS_LLE_H
#define DATAMUNGE_STATS_LLE_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Number of axes and neighbours, ridge fraction, and distance metric.
 *  @par Example
 *  @code
 *  const datamunge_stats_LLEOptions options = {2, 10, 1e-3, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_LLEOptions {
  size_t n_components;                  /**< Requested embedding axes, in [1, n_neighbors). */
  size_t n_neighbors;                   /**< Number of neighbours per row, at least two. */
  double regularization;                /**< Nonnegative ridge as a fraction of the local Gram trace. */
  datamunge_stats_DistanceMetric metric; /**< Distance on the unscaled features. */
} datamunge_stats_LLEOptions;

/** @brief Owned LLE outputs. Release them with datamunge_stats_LLEFit_clear().
 *  @par Example
 *  @code
 *  datamunge_stats_LLEFit fit = {0};
 *  datamunge_stats_LLEFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_LLEFit {
  size_t observations;           /**< Number of complete observations, n. */
  size_t n_neighbors;            /**< Neighbours per observation, k. */
  size_t n_components;           /**< Embedding dimensions, d. */
  size_t connected_components;   /**< Number of components of the symmetric neighbour graph. */
  size_t* kept_rows;             /**< n original zero-based row indices. */
  size_t* neighbors;             /**< n by k row-major neighbour indices in fitted-row order. */
  double* weights;               /**< n by k row-major reconstruction weights. */
  double* reconstruction_errors; /**< n squared errors in the original feature space. */
  int* component_labels;         /**< n component labels numbered by first occurrence. */
  double* eigenvalues;           /**< n descending eigenvalues, with trivial zero modes at the end. */
  double* embedding;             /**< n by d row-major coordinates, smallest nontrivial axes first. */
} datamunge_stats_LLEFit;

/** @brief Releases owned fit buffers and resets the record.
 *  @param fit A library-created or zero-initialized fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_LLEFit fit = {0};
 *  datamunge_stats_LLEFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_LLEFit_clear(datamunge_stats_LLEFit* fit);

/** @brief Checks fitting controls before reading feature columns.
 *  @param features Number of feature columns.
 *  @param options Required fitting controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid controls or no features.
 *  @par Example
 *  @code
 *  const datamunge_stats_LLEOptions options = {1, 2, 1e-3, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  datamunge_stats_lle_check(1, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_lle_check(size_t features, const datamunge_stats_LLEOptions* options);

/** @brief Computes affine reconstruction weights for one observation.
 *  All weights are equal when the local Gram matrix is zero or its solve
 *  cannot produce a finite nonzero weight sum.
 *  @param point Borrowed feature coordinates.
 *  @param neighbors Borrowed coordinate views of the same length as point.
 *  @param count Number of neighbours, at least one.
 *  @param regularization Nonnegative ridge as a fraction of the local Gram trace.
 *  @param out Caller-owned strided buffer with one weight per neighbour.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double points[] = {-1, 0, 1};
 *  const datamunge_cvec_f64 neighbours[] = {{points, 1, 1}, {points + 2, 1, 1}};
 *  double weights[2];
 *  datamunge_stats_lle_reconstruction_weights(datamunge_cvec_f64_of(points + 1, 1),
 *      neighbours, 2, 0, datamunge_vec_f64_of(weights, 2)); // both 0.5
 *  @endcode
 *  @par References
 *  Saul and Roweis (2003), https://www.jmlr.org/papers/v4/saul03a.html.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_lle_reconstruction_weights(datamunge_cvec_f64 point,
    const datamunge_cvec_f64* neighbors, size_t count, double regularization, datamunge_vec_f64 out);

/** @brief Fits one neighbour graph and embeds its smallest nontrivial eigenvectors.
 *  Drops incomplete rows. Neighbours are ranked by distance and then lower
 *  fitted-row index. Component indicators are shifted above the spectrum.
 *  @param values Borrowed per-feature arrays of nrows doubles each.
 *  @param valid Optional validity buffers; a NULL array or entry means all rows present.
 *  @param features Number of feature columns.
 *  @param nrows Number of rows before dropping missing values.
 *  @param options Required fitting controls.
 *  @param out Receives the owned fit or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a decomposition status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3};
 *  const double* columns[] = {x};
 *  const datamunge_stats_LLEOptions options = {1, 2, 1e-3, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
 *  datamunge_stats_LLEFit fit = {0};
 *  if (datamunge_stats_fit_lle(columns, NULL, 1, 4, &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu\n", fit.connected_components); // 1
 *  datamunge_stats_LLEFit_clear(&fit);
 *  @endcode
 *  @par References
 *  Roweis and Saul (2000), doi:10.1126/science.290.5500.2323.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_lle(const double* const* values, const uint8_t* const* valid,
    size_t features, size_t nrows, const datamunge_stats_LLEOptions* options, datamunge_stats_LLEFit* out);

/** @brief Computes the LLE reconstruction cost of a centred, unit-length coordinate.
 *  @param neighbors Borrowed array of neighbour-index views, one per row.
 *  @param weights Borrowed weight views parallel to neighbors.
 *  @param rows Number of fitted rows.
 *  @param values One candidate coordinate per row.
 *  @param out Receives the squared normalized reconstruction residual.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched buffers, invalid indices or
 *          constant values, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const size_t index[] = {1, 0};
 *  const double w[] = {1, 1}, coord[] = {-1, 1};
 *  const datamunge_cvec_sz neighbors[] = {{index, 1, 1}, {index + 1, 1, 1}};
 *  const datamunge_cvec_f64 weights[] = {{w, 1, 1}, {w + 1, 1, 1}};
 *  double cost;
 *  datamunge_stats_lle_cost(neighbors, weights, 2, datamunge_cvec_f64_of(coord, 2), &cost); // 4
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_lle_cost(const datamunge_cvec_sz* neighbors,
    const datamunge_cvec_f64* weights, size_t rows, datamunge_cvec_f64 values, double* out);

/** @brief Draws two coordinates, optionally grouped by sorted label.
 *  @param plot Destination builder, which copies scene data.
 *  @param embedding Borrowed fitted coordinates.
 *  @param dimension_x Zero-based horizontal column.
 *  @param dimension_y Zero-based vertical column.
 *  @param labels NULL for a single layer, or one text per row.
 *  @param label_count Number of labels, or zero with NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY,
 *          or a builder failure.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_lle_plot_embedding(&builder, datamunge_cmat_f64_of(x, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_lle_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count);

DATAMUNGE_C_END
#endif
