/** @file pca.h
 *  @brief Covariance/correlation PCA: checked long double preprocessing, a normalized Jacobi
 *         eigensolve of the Gram matrix, frozen projections and reconstruction diagnostics.
 *
 *  Matrices are row-major. Arithmetic that cannot be represented as a finite double fails with
 *  DATAMUNGE_INVALID_ARGUMENT ("PCA: nonfinite or unrepresentable arithmetic").
 *
 *  C++: datamunge/stats/pca.hpp wraps this API (DataFrame schema checks, result frames and
 *  summaries stay C++).
 *
 *  Reference: K. Pearson (1901), On lines and planes of closest fit to systems of points in space.
 */
#ifndef DATAMUNGE_STATS_PCA_H
#define DATAMUNGE_STATS_PCA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Preprocessing switches (PCAOptions; both default true). */
typedef struct datamunge_stats_PCAOptions {
  bool center; /**< Subtract training means. */
  bool scale;  /**< Divide by the training RMS about the origin (zero RMS becomes one). */
} datamunge_stats_PCAOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_PCAResult_free()). */
typedef struct datamunge_stats_PCAResult {
  size_t* kept_rows;           /**< Original indices of the complete rows (observations of them). */
  size_t observations;         /**< Complete rows n (>= 2). */
  size_t features;             /**< Features p. */
  double* means;               /**< p training offsets (zeros without centring). */
  double* scales;              /**< p positive training divisors. */
  double* covariance;          /**< p x p preprocessed Gram matrix / (n - 1). */
  double* loadings;            /**< p x p orthonormal axes in columns. */
  double* explained_variance;  /**< p descending eigenvalues, negatives clipped to zero. */
  double* scores;              /**< n x p training scores. */
  size_t rank;                 /**< Eigenvalues above 64 max(n, p) eps times the largest. */
} datamunge_stats_PCAResult;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_PCAResult_free(datamunge_stats_PCAResult* result);

/** @brief Fits all p axes on the rows of the feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features (positive).
 *  @param nrows Rows per column.
 *  @param options Preprocessing switches.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features, fewer than two complete rows or
 *          nonfinite values/arithmetic; decomposition errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_fit(const double* const* values, const uint8_t* const* valid,
                                                         size_t features, size_t nrows,
                                                         const datamunge_stats_PCAOptions* options,
                                                         datamunge_stats_PCAResult* out);

/** @brief Applies the frozen offsets and divisors to query columns (no row dropping).
 *  @param values Per-feature value arrays.
 *  @param valid Per-feature validity arrays (NULL entries: no nulls).
 *  @param features Number of features p.
 *  @param nrows Query rows m.
 *  @param means p offsets.  @param scales p divisors.
 *  @param out Receives the m x p preprocessed matrix.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null ("PCA: null query feature") or nonfinite value. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_preprocess(const double* const* values,
                                                                const uint8_t* const* valid, size_t features,
                                                                size_t nrows, const double* means,
                                                                const double* scales, double* out);

/** @brief Scores of preprocessed rows: out = z * loadings with long double accumulation.
 *  @param z m x p preprocessed rows.  @param loadings p x c axes.
 *  @param out m x c scores.
 *  @return DATAMUNGE_INVALID_ARGUMENT for mismatched shapes or a nonfinite score. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_project(datamunge_cmat_f64 z, datamunge_cmat_f64 loadings,
                                                             datamunge_mat_f64 out);

/** @brief Original-unit reconstruction mean + scale * (t_k V_k^T) from the leading @p components.
 *  @param scores m x p scores.  @param loadings p x p axes.
 *  @param means p offsets.  @param scales p divisors.
 *  @param components Leading axes used (<= p).
 *  @param out m x p reconstruction.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid prefix or nonfinite result. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_reconstruct(datamunge_cmat_f64 scores,
                                                                 datamunge_cmat_f64 loadings, const double* means,
                                                                 const double* scales, size_t components,
                                                                 datamunge_mat_f64 out);

/** @brief Reconstruction error of preprocessed rows for every prefix 0..p.
 *  @param z m x p preprocessed rows (m positive).  @param loadings p x p axes.
 *  @param scales p divisors.
 *  @param sse,rmse,original_rmse Each receives p + 1 values (preprocessed SSE, preprocessed RMSE,
 *         original-unit RMSE).
 *  @return DATAMUNGE_INVALID_ARGUMENT for no rows or nonfinite errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_reconstruction_curve(datamunge_cmat_f64 z,
                                                                          datamunge_cmat_f64 loadings,
                                                                          const double* scales, double* sse,
                                                                          double* rmse, double* original_rmse);

/** @brief Shares of the total energy (all zeros for zero energy).
 *  @param variance p eigenvalues.  @param p Count.  @param out Receives p shares. */
DATAMUNGE_C_API void datamunge_stats_pca_variance_ratio(const double* variance, size_t p, double* out);

/** @brief Cumulative shares in component order.
 *  @param variance p eigenvalues.  @param p Count.  @param out Receives p running shares. */
DATAMUNGE_C_API void datamunge_stats_pca_cumulative_variance_ratio(const double* variance, size_t p, double* out);

/** @brief Remaining training SSE after each prefix: (n - 1) times the eigenvalue tail beyond it.
 *  @param variance p eigenvalues.  @param p Count.  @param observations n.
 *  @param out Receives p values.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an unrepresentable value. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_tail_sse(const double* variance, size_t p, size_t observations,
                                                              double* out);

/** @brief Training scores on two components (PCA::plot_scores), axis labels "PCk (share%)".
 *  @param scores n x p scores.  @param variance p eigenvalues.
 *  @param component_x,component_y Components (< p).
 *  @param labels One group per row, or NULL for one ungrouped layer.
 *  @param nlabels Number of labels (n when @p labels is not NULL).
 *  @return DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_plot_scores(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 scores,
                                                                 const double* variance, size_t component_x,
                                                                 size_t component_y, const datamunge_text* labels,
                                                                 size_t nlabels);

/** @brief Scree bar plot of every component's percentage (PCA::plot_scree).
 *  @param variance p eigenvalues.  @param n Count.
 *  @return Plot errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_plot_scree(datamunge_plot_PlotBuilder* p, const double* variance,
                                                                size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PCA_H */
