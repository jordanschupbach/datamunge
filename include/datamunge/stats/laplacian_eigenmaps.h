/** @file laplacian_eigenmaps.h
 *  @brief Laplacian Eigenmaps: a heat-kernel k-nearest-neighbour graph embedded by the smallest
 *         nontrivial eigenvectors of its symmetric normalized Laplacian.
 *
 *  C++: datamunge/stats/laplacian_eigenmaps.hpp wraps this API (DataFrame schema checks and
 *  summaries stay C++).
 *
 *  Reference: M. Belkin and P. Niyogi (2003), Laplacian eigenmaps for dimensionality reduction
 *  and data representation, Neural Computation 15(6).
 */
#ifndef DATAMUNGE_STATS_LAPLACIAN_EIGENMAPS_H
#define DATAMUNGE_STATS_LAPLACIAN_EIGENMAPS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit settings (same fields and defaults as LaplacianEigenmapsOptions).
 *  @par Example
 *  @code
 *  datamunge_stats_LaplacianEigenmapsOptions options = datamunge_stats_laplacian_eigenmaps_defaults();
 *  options.n_neighbors = 4;
 *  @endcode
 */
typedef struct datamunge_stats_LaplacianEigenmapsOptions {
  size_t n_components; /**< Embedding dimensions (default 2). */
  size_t n_neighbors;  /**< Neighbours per point in the symmetric k-NN graph (default 10). */
  double heat_kernel_t; /**< Heat-kernel bandwidth t: weight exp(-|x_i - x_j|^2 / t) (default 1). */
} datamunge_stats_LaplacianEigenmapsOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_LaplacianEigenmapsResult_free()).
 *  @par Example
 *  @code
 *  datamunge_stats_LaplacianEigenmapsResult result = {0};
 *  datamunge_stats_LaplacianEigenmapsResult_free(&result);
 *  @endcode
 */
typedef struct datamunge_stats_LaplacianEigenmapsResult {
  size_t* kept_rows;   /**< Original indices of the complete rows used (observations of them). */
  size_t observations; /**< Complete rows used, n. */
  double* eigenvalues; /**< n_components nontrivial Laplacian eigenvalues, ascending. */
  size_t n_components; /**< Embedding dimensions k. */
  double* embedding;   /**< n x k row-major embedding (D^-1/2 times the eigenvectors). */
} datamunge_stats_LaplacianEigenmapsResult;

/** @brief Returns the default options.
 *  @return Two dimensions, ten neighbours and heat-kernel bandwidth 1.
 *  @par Example
 *  @code
 *  const datamunge_stats_LaplacianEigenmapsOptions options = datamunge_stats_laplacian_eigenmaps_defaults();
 *  printf("%zu\n", options.n_components); // 2
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_LaplacianEigenmapsOptions datamunge_stats_laplacian_eigenmaps_defaults(void);

/** @brief Releases the owned arrays and resets the result to zero.
 *  @param result A library-created or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_LaplacianEigenmapsResult result = {0};
 *  datamunge_stats_LaplacianEigenmapsResult_free(&result);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_LaplacianEigenmapsResult_free(datamunge_stats_LaplacianEigenmapsResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @param features Number of feature columns.
 *  @param options Required settings.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing settings, no features,
 *          zero components, fewer than two neighbours or a nonpositive bandwidth.
 *  @par Example
 *  @code
 *  const datamunge_stats_LaplacianEigenmapsOptions options = datamunge_stats_laplacian_eigenmaps_defaults();
 *  printf("%s\n", datamunge_status_name(datamunge_stats_laplacian_eigenmaps_check(1, &options))); // ok
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_check(
    size_t features, const datamunge_stats_LaplacianEigenmapsOptions* options);

/** @brief Fits on the rows of the feature columns that have no null.
 *  Neighbours are the n_neighbors nearest by squared Euclidean distance, ties broken by the
 *  lower row index.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Required settings.
 *  @param out Receives the owned fit on success, or a zero result on failure.
 *             Release any previously owned fit before reusing this output.
 *  @return datamunge_stats_laplacian_eigenmaps_check() errors; DATAMUNGE_INVALID_ARGUMENT for
 *          missing buffers, too few complete rows or an isolated point; DATAMUNGE_LENGTH_ERROR,
 *          decomposition errors or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3};
 *  const double* values[] = {x};
 *  const datamunge_stats_LaplacianEigenmapsOptions options = {1, 2, 1};
 *  datamunge_stats_LaplacianEigenmapsResult result = {0};
 *  if (datamunge_stats_laplacian_eigenmaps_fit(values, NULL, 1, 4, &options, &result) == DATAMUNGE_OK)
 *    printf("%zu\n", result.observations); // 4
 *  datamunge_stats_LaplacianEigenmapsResult_free(&result);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_fit(
    const double* const* values, const uint8_t* const* valid, size_t features, size_t nrows,
    const datamunge_stats_LaplacianEigenmapsOptions* options, datamunge_stats_LaplacianEigenmapsResult* out);

/** @brief Draws two embedding dimensions (LaplacianEigenmaps::plot_embedding).
 *  @param p Builder to write into. The builder copies the plotted values and labels.
 *  @param embedding n x k embedding.
 *  @param dimension_x Horizontal dimension (< k).
 *  @param dimension_y Vertical dimension (< k).
 *  @param labels One group per row, or NULL for one ungrouped layer.
 *  @param nlabels Number of labels (n when @p labels is provided, otherwise zero).
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for an invalid dimension,
 *          DATAMUNGE_INVALID_ARGUMENT for missing inputs or a label count mismatch,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  const double coordinates[] = {0, 1, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_laplacian_eigenmaps_plot(&builder, datamunge_cmat_f64_of(coordinates, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_plot(datamunge_plot_PlotBuilder* p,
                                                                          datamunge_cmat_f64 embedding,
                                                                          size_t dimension_x, size_t dimension_y,
                                                                          const datamunge_text* labels,
                                                                          size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LAPLACIAN_EIGENMAPS_H */
