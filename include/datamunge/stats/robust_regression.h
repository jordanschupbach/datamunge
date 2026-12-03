/** @file robust_regression.h
 *  @brief Robust linear regression by iteratively reweighted least squares (Huber or Tukey
 *         bisquare weights, MAD or fixed scale).
 *
 *  C++: datamunge/stats/robust_regression.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_ROBUST_REGRESSION_H
#define DATAMUNGE_STATS_ROBUST_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Residual weight function. */
typedef enum datamunge_stats_RobustRegressionLoss {
  DATAMUNGE_STATS_ROBUST_LOSS_HUBER = 0,         /**< Clips the influence of large residuals. */
  DATAMUNGE_STATS_ROBUST_LOSS_TUKEY_BISQUARE = 1 /**< Redescends to zero at the cutoff. */
} datamunge_stats_RobustRegressionLoss;

/** @brief Stopping diagnostic. */
typedef enum datamunge_stats_RobustRegressionStatus {
  DATAMUNGE_STATS_ROBUST_CONVERGED = 0,         /**< Relative fitted-value change reached tolerance. */
  DATAMUNGE_STATS_ROBUST_ITERATION_LIMIT = 1,   /**< The reweighting limit was reached. */
  DATAMUNGE_STATS_ROBUST_ZERO_SCALE = 2,        /**< The median absolute residual is zero. */
  DATAMUNGE_STATS_ROBUST_RANK_DEFICIENT = 3,    /**< Reweighting lost design rank (last coefficients kept). */
  DATAMUNGE_STATS_ROBUST_LINEAR_SOLVE_LIMIT = 4 /**< The weighted design's SVD reached its sweep limit. */
} datamunge_stats_RobustRegressionStatus;

/** @brief Fitting controls (C++ RobustRegressionOptions; optionals as has_ flags). */
typedef struct datamunge_stats_RobustRegressionOptions {
  datamunge_stats_RobustRegressionLoss loss; /**< Weight function (default Huber). */
  int has_tuning_constant;                   /**< Nonzero to use tuning_constant. */
  double tuning_constant;                    /**< Positive cutoff (default 1.345 Huber, 4.685 Tukey). */
  int has_fixed_scale;                       /**< Nonzero to use fixed_scale. */
  double fixed_scale;                        /**< Positive scale in response units. */
  const double* initial_coefficients;        /**< Finite starting coefficients (borrowed), or NULL. */
  size_t initial_coefficients_size;          /**< 0 selects least squares, else p. */
  size_t max_iterations;                     /**< Positive update limit (default 100). */
  double tolerance;                          /**< Positive tolerance (default 1e-8). */
} datamunge_stats_RobustRegressionOptions;

/** @brief Fit (C++ RobustRegressionResult); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_RobustRegressionResult {
  size_t p;              /**< Number of coefficients. */
  size_t n;              /**< Number of residuals and weights. */
  double* coefficients;  /**< Coefficients in design column order. */
  double* residuals;     /**< Response minus fitted response. */
  double* weights;       /**< Last implied robust weights. */
  double scale;          /**< Final scale in response units. */
  double relative_change; /**< Last completed change divided by its scale (0 before any update). */
  size_t iterations;     /**< Completed weighted least-squares updates. */
  datamunge_stats_RobustRegressionStatus status; /**< Stopping diagnostic. */
} datamunge_stats_RobustRegressionResult;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_RobustRegressionOptions datamunge_stats_RobustRegressionOptions_default(void);
/** @brief Releases the result arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_RobustRegressionResult_clear(datamunge_stats_RobustRegressionResult* r);

/** @brief Fits an M-estimator by IRLS on column- and response-scaled data.
 *  @param design n x p design (n > p, finite, full column rank).
 *  @param response n responses.
 *  @param options Controls, or NULL for the defaults.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (initial SVD sweep limit), OVERFLOW or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_robust_regression(
    datamunge_cmat_f64 design, datamunge_cvec_f64 response, const datamunge_stats_RobustRegressionOptions* options,
    datamunge_stats_RobustRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ROBUST_REGRESSION_H */
