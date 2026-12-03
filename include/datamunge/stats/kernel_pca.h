/** @file kernel_pca.h
 *  @brief Kernel PCA: stable double centering of a linear, RBF or polynomial Gram matrix,
 *         rank-aware spectral coordinates and frozen query projection.
 *
 *  Matrices are row-major. Kernel arithmetic runs in long double; a value that cannot be
 *  represented as a finite double fails with DATAMUNGE_INVALID_ARGUMENT ("KernelPCA: nonfinite
 *  or unrepresentable kernel geometry").
 *
 *  C++: datamunge/stats/kernel_pca.hpp wraps this API (DataFrame schema checks, result frames
 *  and summaries stay C++).
 *
 *  Reference: B. Schoelkopf, A. Smola and K.-R. Mueller (1998), Nonlinear component analysis as
 *  a kernel eigenvalue problem, Neural Computation 10(5).
 */
#ifndef DATAMUNGE_STATS_KERNEL_PCA_H
#define DATAMUNGE_STATS_KERNEL_PCA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Kernel family. */
typedef enum datamunge_stats_KernelPCAKernel {
  DATAMUNGE_STATS_KERNEL_PCA_LINEAR = 0,    /**< x . y, centred through the feature means. */
  DATAMUNGE_STATS_KERNEL_PCA_RBF = 1,       /**< exp(-gamma |x - y|^2) (computed as expm1). */
  DATAMUNGE_STATS_KERNEL_PCA_POLYNOMIAL = 2 /**< (gamma x . y + coef0)^degree. */
} datamunge_stats_KernelPCAKernel;

/** @brief Fit settings (KernelPCAOptions; the kernel is given by name). */
typedef struct datamunge_stats_KernelPCAOptions {
  size_t n_components;   /**< Retained dimension (default 2). */
  datamunge_text kernel; /**< "linear", "rbf" or "polynomial". */
  double gamma;          /**< RBF inverse squared length scale / polynomial dot scale (default 1). */
  double degree;         /**< Polynomial degree, a positive integer (default 3). */
  double coef0;          /**< Polynomial offset, nonnegative (default 1). */
} datamunge_stats_KernelPCAOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_KernelPCAResult_free()). */
typedef struct datamunge_stats_KernelPCAResult {
  datamunge_stats_KernelPCAKernel kernel; /**< Resolved kernel. */
  size_t* kept_rows;                      /**< Original indices of the complete rows (observations of them). */
  size_t observations;                    /**< Complete rows n. */
  size_t features;                        /**< Features p. */
  size_t n_components;                    /**< Retained dimension k. */
  double* training;                       /**< n x p raw finite predictors. */
  long double* feature_mean;              /**< p raw means. */
  long double* kernel_mean;               /**< n row means of the uncentred kernel values. */
  long double kernel_grand_mean;          /**< Grand mean of the uncentred kernel values. */
  double* kernel_matrix;                  /**< n x n raw kernel matrix. */
  double* centered;                       /**< n x n centred kernel. */
  double* all_eigenvalues;                /**< n descending eigenvalues of the centred kernel. */
  double* eigenvalues;                    /**< k retained eigenvalues. */
  double* dual;                           /**< n x k coefficients V / sqrt(lambda). */
  double* embedding;                      /**< n x k coordinates V sqrt(lambda). */
  double tolerance;                       /**< 64 eps n max(0, largest eigenvalue). */
  size_t rank;                            /**< Eigenvalues above the tolerance, at most n - 1. */
} datamunge_stats_KernelPCAResult;

/** @brief Borrowed view of a fit for projecting new rows. */
typedef struct datamunge_stats_KernelPCAModel {
  datamunge_stats_KernelPCAKernel kernel; /**< Kernel family. */
  double gamma;                           /**< Kernel scale. */
  double degree;                          /**< Polynomial degree. */
  double coef0;                           /**< Polynomial offset. */
  size_t observations;                    /**< Training rows n. */
  size_t features;                        /**< Features p. */
  size_t n_components;                    /**< Retained dimension k. */
  const double* training;                 /**< n x p training predictors. */
  const long double* feature_mean;        /**< p feature means. */
  const long double* kernel_mean;         /**< n kernel row means. */
  long double kernel_grand_mean;          /**< Kernel grand mean. */
  const double* dual;                     /**< n x k dual coefficients. */
} datamunge_stats_KernelPCAModel;

/** @brief Per-row outcome of datamunge_stats_kernel_pca_project(). */
typedef enum datamunge_stats_KernelPCARowStatus {
  DATAMUNGE_STATS_KERNEL_PCA_OK = 0,                 /**< Projected. */
  DATAMUNGE_STATS_KERNEL_PCA_MISSING_PREDICTOR = 1,  /**< A predictor is null. */
  DATAMUNGE_STATS_KERNEL_PCA_NONFINITE_PREDICTOR = 2 /**< A predictor is NaN or infinite. */
} datamunge_stats_KernelPCARowStatus;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_KernelPCAResult_free(datamunge_stats_KernelPCAResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @param features Number of feature columns.
 *  @param options Settings.
 *  @param kernel Receives the resolved kernel.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features or components, an unknown kernel, or
 *          invalid gamma, degree or coef0. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_check(size_t features,
                                                                  const datamunge_stats_KernelPCAOptions* options,
                                                                  datamunge_stats_KernelPCAKernel* kernel);

/** @brief Fits on the rows of the feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return datamunge_stats_kernel_pca_check() errors; DATAMUNGE_INVALID_ARGUMENT for nonfinite
 *          retained values, too few rows, a zero-rank or materially negative centred kernel or
 *          too many components; decomposition errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_fit(const double* const* values, const uint8_t* const* valid,
                                                                size_t features, size_t nrows,
                                                                const datamunge_stats_KernelPCAOptions* options,
                                                                datamunge_stats_KernelPCAResult* out);

/** @brief Uncentred kernel value of two p-vectors, with the RBF constant one removed
 *         (expm1(-gamma |a - b|^2)) for accurate centering.
 *  @param model Kernel family and parameters (only kernel, gamma, degree and coef0 are read).
 *  @param a,b Predictor vectors.  @param p Their length.  @param out Receives the value.
 *  @return DATAMUNGE_INVALID_ARGUMENT when the value is not representable as a finite double. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_kernel_value(const datamunge_stats_KernelPCAModel* model,
                                                                         const double* a, const double* b, size_t p,
                                                                         long double* out);

/** @brief Projects query rows with the frozen centering.
 *  @param model The fit.
 *  @param values Per-feature query arrays (model->features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (NULL entries: no nulls).
 *  @param nrows Query rows m.
 *  @param scores Receives m x k scores (NaN for a row that is not projected).
 *  @param norm_squared Receives m centred feature-space norms (NaN for such a row).
 *  @param projected_squared Receives m retained squared norms (NaN for such a row).
 *  @param status Receives m row outcomes.
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable kernel geometry; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_project(const datamunge_stats_KernelPCAModel* model,
                                                                    const double* const* values,
                                                                    const uint8_t* const* valid, size_t nrows,
                                                                    double* scores, double* norm_squared,
                                                                    double* projected_squared,
                                                                    datamunge_stats_KernelPCARowStatus* status);

/** @brief Spectrum table columns (KernelPCA::spectrum).
 *  @param all_eigenvalues n eigenvalues.  @param n Count (>= 2).  @param rank Numerical rank.
 *  @param variance,share,cumulative,residual Each receives n values. */
DATAMUNGE_C_API void datamunge_stats_kernel_pca_spectrum(const double* all_eigenvalues, size_t n, size_t rank,
                                                         double* variance, double* share, double* cumulative,
                                                         double* residual);

/** @brief Fit diagnostics (KernelPCA::diagnostics).
 *  @param all_eigenvalues n eigenvalues.  @param rank Numerical rank.
 *  @param eigenvalues k retained eigenvalues.
 *  @param centered n x n centred kernel.  @param dual n x k dual coefficients.
 *  @param embedding n x k coordinates.  @param n Training rows.  @param k Retained dimension.
 *  @param out Receives trace, retained_share, mean_residual_energy, max_centered_row_mean and
 *         relative_eigen_residual.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an unrepresentable trace. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_diagnostics(const double* all_eigenvalues, size_t rank,
                                                                        const double* eigenvalues,
                                                                        const double* centered, const double* dual,
                                                                        const double* embedding, size_t n, size_t k,
                                                                        double out[5]);

/** @brief Training coordinates on two components (KernelPCA::plot_embedding).
 *  @param embedding n x k coordinates.
 *  @param component_x,component_y Components (< k).
 *  @param labels One group per row, or NULL for one layer labelled "observations".
 *  @param nlabels Number of labels (n when @p labels is not NULL).
 *  @return DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_pca_plot(datamunge_plot_PlotBuilder* p,
                                                                 datamunge_cmat_f64 embedding, size_t component_x,
                                                                 size_t component_y, const datamunge_text* labels,
                                                                 size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KERNEL_PCA_H */
