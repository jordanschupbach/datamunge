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

/** @brief Fit settings (same fields and defaults as LaplacianEigenmapsOptions). */
typedef struct datamunge_stats_LaplacianEigenmapsOptions {
  size_t n_components; /**< Embedding dimensions (default 2). */
  size_t n_neighbors;  /**< Neighbours per point in the symmetric k-NN graph (default 10). */
  double heat_kernel_t; /**< Heat-kernel bandwidth t: weight exp(-|x_i - x_j|^2 / t) (default 1). */
} datamunge_stats_LaplacianEigenmapsOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_LaplacianEigenmapsResult_free()). */
typedef struct datamunge_stats_LaplacianEigenmapsResult {
  size_t* kept_rows;   /**< Original indices of the complete rows used (observations of them). */
  size_t observations; /**< Complete rows used, n. */
  double* eigenvalues; /**< n_components nontrivial Laplacian eigenvalues, ascending. */
  size_t n_components; /**< Embedding dimensions k. */
  double* embedding;   /**< n x k row-major embedding (D^-1/2 times the eigenvectors). */
} datamunge_stats_LaplacianEigenmapsResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_LaplacianEigenmapsOptions datamunge_stats_laplacian_eigenmaps_defaults(void);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_LaplacianEigenmapsResult_free(datamunge_stats_LaplacianEigenmapsResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @param features Number of feature columns.
 *  @param options Settings.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features, zero components, fewer than two
 *          neighbours or a nonpositive bandwidth. */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_check(
    size_t features, const datamunge_stats_LaplacianEigenmapsOptions* options);

/** @brief Fits on the rows of the feature columns that have no null.
 *  Neighbours are the n_neighbors nearest by squared Euclidean distance, ties broken by the
 *  lower row index.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return datamunge_stats_laplacian_eigenmaps_check() errors; DATAMUNGE_INVALID_ARGUMENT for
 *          too few complete rows or an isolated point; decomposition errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_fit(
    const double* const* values, const uint8_t* const* valid, size_t features, size_t nrows,
    const datamunge_stats_LaplacianEigenmapsOptions* options, datamunge_stats_LaplacianEigenmapsResult* out);

/** @brief Draws two embedding dimensions (LaplacianEigenmaps::plot_embedding).
 *  @param p Builder to write into.
 *  @param embedding n x k embedding.
 *  @param dimension_x Horizontal dimension (< k).
 *  @param dimension_y Vertical dimension (< k).
 *  @param labels One group per row, or NULL for one ungrouped layer.
 *  @param nlabels Number of labels (must be n when @p labels is not NULL).
 *  @return DATAMUNGE_OUT_OF_RANGE for a bad dimension, DATAMUNGE_INVALID_ARGUMENT for a label
 *          count mismatch, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_laplacian_eigenmaps_plot(datamunge_plot_PlotBuilder* p,
                                                                          datamunge_cmat_f64 embedding,
                                                                          size_t dimension_x, size_t dimension_y,
                                                                          const datamunge_text* labels,
                                                                          size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LAPLACIAN_EIGENMAPS_H */
