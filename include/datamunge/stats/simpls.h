/** @file simpls.h
 *  @brief SIMPLS partial least squares (de Jong 1993) with covariance deflation, prefix
 *         predictions and fold cross-validation of the component count.
 *
 *  C++: datamunge/stats/simpls.hpp wraps this API. A fit returned by the library owns its arrays
 *  (release with datamunge_stats_SIMPLSFit_clear()); a fit assembled by the caller from borrowed
 *  arrays may be passed to the coefficient and prediction functions but must not be cleared.
 */
#ifndef DATAMUNGE_STATS_SIMPLS_H
#define DATAMUNGE_STATS_SIMPLS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Preprocessing and numerical controls (C++ SIMPLSOptions). */
typedef struct datamunge_stats_SIMPLSOptions {
  int scale_predictors; /**< Standardize nonconstant predictor columns (default 0). */
  int scale_responses;  /**< Standardize nonconstant response columns (default 0). */
  double tolerance;     /**< Relative cutoff in (0,1) (default 1e-12). */
} datamunge_stats_SIMPLSOptions;

/** @brief Fitted component path (C++ SIMPLSFit). Matrices are row-major; components = score_weights.cols. */
typedef struct datamunge_stats_SIMPLSFit {
  double* predictor_means;            /**< Training predictor column means. */
  size_t predictor_count;             /**< Length of predictor_means (p). */
  double* response_means;             /**< Training response column means. */
  size_t response_count;              /**< Length of response_means (q). */
  datamunge_mat_f64 score_weights;    /**< p x k coefficients for scores on centered predictors. */
  datamunge_mat_f64 scores;           /**< n x k unit-norm training scores. */
  datamunge_mat_f64 x_loadings;       /**< p x k predictor loadings. */
  datamunge_mat_f64 y_loadings;       /**< q x k response loadings. */
} datamunge_stats_SIMPLSFit;

/** @brief Cross-validated component count (C++ SIMPLSCrossValidation). */
typedef struct datamunge_stats_SIMPLSCrossValidation {
  size_t selected_components;  /**< Smallest count attaining the minimum held-out loss. */
  double* mean_squared_error;  /**< Library-allocated pooled held-out MSE per count, from zero. */
  size_t mse_size;             /**< Length of mean_squared_error. */
  datamunge_stats_SIMPLSFit fit; /**< Full-data fit trimmed to the selected count (owned). */
} datamunge_stats_SIMPLSCrossValidation;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_SIMPLSOptions datamunge_stats_SIMPLSOptions_default(void);
/** @brief Releases a library-allocated fit and zeroes it (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_SIMPLSFit_clear(datamunge_stats_SIMPLSFit* fit);
/** @brief Releases a cross-validation result (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_SIMPLSCrossValidation_clear(datamunge_stats_SIMPLSCrossValidation* cv);

/** @brief Fits up to min(max_components, p, n - 1) SIMPLS components.
 *  @param options Controls, or NULL for the defaults.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (SVD failure), LENGTH_ERROR, OVERFLOW or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_simpls(datamunge_cmat_f64 predictors, datamunge_cmat_f64 response,
                                                            size_t max_components,
                                                            const datamunge_stats_SIMPLSOptions* options,
                                                            datamunge_stats_SIMPLSFit* out);

/** @brief Original-scale p x q regression coefficients of the first @p count components.
 *  @param count Component prefix, or NULL for all.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, LENGTH_ERROR or OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_SIMPLSFit_coefficients(const datamunge_stats_SIMPLSFit* fit,
                                                                        const size_t* count, datamunge_mat_f64 out);

/** @brief Predicts responses (rows x q) from the first @p count components (NULL for all).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, LENGTH_ERROR or OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_SIMPLSFit_predict(const datamunge_stats_SIMPLSFit* fit,
                                                                   datamunge_cmat_f64 predictors, const size_t* count,
                                                                   datamunge_mat_f64 out);

/** @brief Chooses the component count by grouped cross-validation over fold labels.
 *  @return As datamunge_stats_fit_simpls(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cross_validate_simpls(
    datamunge_cmat_f64 predictors, datamunge_cmat_f64 response, const int64_t* fold, size_t fold_size,
    size_t max_components, const datamunge_stats_SIMPLSOptions* options, datamunge_stats_SIMPLSCrossValidation* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SIMPLS_H */
