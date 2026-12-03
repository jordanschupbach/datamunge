/** @file gls.h
 *  @brief Generalized least squares with a known residual covariance, and structured (AR(1) or
 *         compound-symmetry) GLS with a profiled correlation parameter, in long double.
 *
 *  C++: datamunge/stats/gls.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GLS_H
#define DATAMUNGE_STATS_GLS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief GLS fit; arrays are library-allocated (release with
 *  datamunge_stats_GeneralizedLeastSquaresResult_clear()). */
typedef struct datamunge_stats_GeneralizedLeastSquaresResult {
  double* coefficients;  /**< p coefficients in design-column order. */
  double* covariance;    /**< p x p row-major model-based coefficient covariance. */
  size_t p;              /**< Number of coefficients. */
  double* fitted;        /**< n fitted values in input row order. */
  double* residuals;     /**< n residuals (observed minus fitted). */
  size_t n;              /**< Number of observations. */
  double log_likelihood; /**< Gaussian log likelihood at the fitted model. */
} datamunge_stats_GeneralizedLeastSquaresResult;

/** @brief Releases the arrays of @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_GeneralizedLeastSquaresResult_clear(
    datamunge_stats_GeneralizedLeastSquaresResult* r);

/** @brief Within-block residual correlation structure. */
typedef enum datamunge_stats_GlsCorrelation {
  DATAMUNGE_STATS_GLS_CORRELATION_AR1 = 0,              /**< rho to the power of the within-block row distance. */
  DATAMUNGE_STATS_GLS_CORRELATION_COMPOUND_SYMMETRY = 1 /**< Every distinct pair within a block has correlation rho. */
} datamunge_stats_GlsCorrelation;

/** @brief Structured GLS search controls (C++ defaults: no groups, 1e-9, 100, 1e-8). */
typedef struct datamunge_stats_StructuredGlsOptions {
  const int64_t* groups;  /**< Block label per row, or NULL with group_count 0 for one block. */
  size_t group_count;     /**< Number of labels (0 or n). */
  double tolerance;       /**< Absolute convergence tolerance in correlation units. */
  size_t max_iterations;  /**< Positive refinement limit per bracket. */
  double boundary_margin; /**< Fraction of the admissible correlation range excluded at each end. */
} datamunge_stats_StructuredGlsOptions;

/** @brief Structured GLS result (release fit with datamunge_stats_GeneralizedLeastSquaresResult_clear()). */
typedef struct datamunge_stats_StructuredGlsResult {
  datamunge_stats_GeneralizedLeastSquaresResult fit; /**< GLS at the estimated residual covariance. */
  double correlation;       /**< Estimated within-block correlation parameter. */
  double residual_variance; /**< Estimated marginal residual variance. */
  int converged;            /**< Nonzero when all candidate brackets reached tolerance. */
  int at_boundary;          /**< Nonzero when the estimate is near a numerical search endpoint. */
} datamunge_stats_StructuredGlsResult;

/** @brief GLS of @p response (@p response_size values) on @p design (n x p) with the known n x n
 *         @p residual_covariance (finite, symmetric, positive definite).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GLS: invalid design or response", "GLS: design is
 *          rank deficient", "GLS: residual covariance must match the observation count", "GLS: covariance
 *          must be finite and symmetric", "GLS: residual covariance must be positive definite");
 *          DATAMUNGE_RUNTIME_ERROR ("GLS: invalid whitened design column", "GLS: whitened design SVD
 *          reached its sweep limit"); DATAMUNGE_OVERFLOW ("GLS: result exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_generalized_least_squares(
    datamunge_cmat_f64 design, const double* response, size_t response_size, datamunge_cmat_f64 residual_covariance,
    datamunge_stats_GeneralizedLeastSquaresResult* out);

/** @brief Structured GLS: profiles the Gaussian likelihood over the correlation parameter on a
 *         64-interval cosine grid refined by golden-section search around each local maximum.
 *  @param structure  A datamunge_stats_GlsCorrelation value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GLS: invalid structured covariance inputs or
 *          search controls", "GLS: group labels must match the response", and the GLS input errors);
 *          DATAMUNGE_DOMAIN_ERROR ("GLS: correlation requires repeated observations within a block",
 *          "GLS: exact fit has no positive variance estimate"); DATAMUNGE_RUNTIME_ERROR ("GLS:
 *          whitened design lost numerical rank", ...); DATAMUNGE_OVERFLOW ("GLS: positive residual
 *          variance falls below double range", "GLS: result exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_structured_gls(datamunge_cmat_f64 design, const double* response,
                                                               size_t response_size, int structure,
                                                               const datamunge_stats_StructuredGlsOptions* options,
                                                               datamunge_stats_StructuredGlsResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GLS_H */
