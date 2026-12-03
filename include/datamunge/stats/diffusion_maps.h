/** @file diffusion_maps.h
 *  @brief Diffusion Maps: a dense Gaussian kernel with alpha degree correction, its row-stochastic
 *         Markov matrix and the spectral embedding lambda^t psi of the nontrivial modes.
 *
 *  C++: datamunge/stats/diffusion_maps.hpp wraps this API (DataFrame schema checks, the trace's
 *  DenseMatrix copies and summaries stay C++).
 *
 *  Reference: R. R. Coifman and S. Lafon (2006), Diffusion maps, Applied and Computational
 *  Harmonic Analysis 21(1).
 */
#ifndef DATAMUNGE_STATS_DIFFUSION_MAPS_H
#define DATAMUNGE_STATS_DIFFUSION_MAPS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit settings (same fields and defaults as DiffusionMapsOptions). */
typedef struct datamunge_stats_DiffusionMapsOptions {
  size_t n_components;        /**< Retained nontrivial modes (default 2). */
  double heat_kernel_epsilon; /**< Kernel denominator: K = exp(-squared distance / epsilon) (default 1). */
  double alpha;               /**< Degree-correction exponent in [0, 1] (default 0.5). */
  double diffusion_time;      /**< Spectral time t >= 0 (default 1). */
} datamunge_stats_DiffusionMapsOptions;

/** @brief A fit; every array is library-allocated (release with datamunge_stats_DiffusionMapsResult_free()).
 *  The n x n matrices and the degree vectors are filled only when the fit captures them. */
typedef struct datamunge_stats_DiffusionMapsResult {
  size_t* kept_rows;          /**< Original indices of the complete rows (observations of them). */
  size_t observations;        /**< Complete rows n. */
  double* eigenvalues;        /**< n descending eigenvalues of S, roundoff negatives clipped to 0. */
  size_t n_components;        /**< Retained modes k. */
  double* embedding;          /**< n x k row-major lambda^t psi coordinates (mode 0 excluded). */
  double* squared_distances;  /**< n x n squared Euclidean distances (captured). */
  double* kernel;             /**< n x n Gaussian K (captured). */
  double* kernel_degrees;     /**< n row sums of K (captured). */
  double* normalized_kernel;  /**< n x n A = K / (q_i^alpha q_j^alpha) (captured). */
  double* degrees;            /**< n row sums of A (captured). */
  double* stationary;         /**< n stationary probabilities d_i / sum d (captured). */
  double* transition;         /**< n x n row-stochastic P = D^-1 A (captured). */
  double* symmetric;          /**< n x n S = D^-1/2 A D^-1/2 (captured). */
  double* right_eigenvectors; /**< n x n columns psi = D^-1/2 v (captured). */
} datamunge_stats_DiffusionMapsResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_DiffusionMapsOptions datamunge_stats_diffusion_maps_defaults(void);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_DiffusionMapsResult_free(datamunge_stats_DiffusionMapsResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @param features Number of feature columns.
 *  @param options Settings.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features, zero components, a nonpositive or
 *          nonfinite epsilon, alpha outside [0, 1] or a negative/nonfinite time. */
DATAMUNGE_C_API datamunge_status datamunge_stats_diffusion_maps_check(size_t features,
                                                                      const datamunge_stats_DiffusionMapsOptions* options);

/** @brief Fits on the rows of the feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Settings.
 *  @param capture Nonzero to keep the intermediate matrices in @p out.
 *  @param max_observations Complete-row cap (0: none).
 *  @param out Receives the fit.
 *  @return datamunge_stats_diffusion_maps_check() errors; DATAMUNGE_INVALID_ARGUMENT for too
 *          few complete rows or nonfinite features; DATAMUNGE_LENGTH_ERROR over the cap or the
 *          dense capacity; DATAMUNGE_OVERFLOW for an unrepresentable distance;
 *          DATAMUNGE_RUNTIME_ERROR for a disconnected kernel or a materially negative spectrum;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_diffusion_maps_fit(const double* const* values,
                                                                    const uint8_t* const* valid, size_t features,
                                                                    size_t nrows,
                                                                    const datamunge_stats_DiffusionMapsOptions* options,
                                                                    int capture, size_t max_observations,
                                                                    datamunge_stats_DiffusionMapsResult* out);

/** @brief Draws two embedding dimensions (DiffusionMaps::plot_embedding).
 *  @param p Builder to write into.
 *  @param embedding n x k embedding.
 *  @param dimension_x Horizontal dimension (< k).
 *  @param dimension_y Vertical dimension (< k).
 *  @param labels One group per row, or NULL for one ungrouped layer.
 *  @param nlabels Number of labels (must be n when @p labels is not NULL).
 *  @return DATAMUNGE_OUT_OF_RANGE for a bad dimension, DATAMUNGE_INVALID_ARGUMENT for a label
 *          count mismatch, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_diffusion_maps_plot(datamunge_plot_PlotBuilder* p,
                                                                     datamunge_cmat_f64 embedding, size_t dimension_x,
                                                                     size_t dimension_y, const datamunge_text* labels,
                                                                     size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DIFFUSION_MAPS_H */
