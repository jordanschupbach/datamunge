/** @file fused_lasso.h
 *  @brief Least squares with l1 and adjacent-difference (fused) penalties on ordered slopes.
 *
 *  C++: datamunge/stats/fused_lasso.hpp (FusedLassoOptions, FusedLassoSegment, FusedLassoFit) wraps this API.
 */
#ifndef DATAMUNGE_STATS_FUSED_LASSO_H
#define DATAMUNGE_STATS_FUSED_LASSO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Penalties and solver controls (C++ FusedLassoOptions). */
typedef struct datamunge_stats_FusedLassoOptions {
  double lambda_l1;         /**< Nonnegative slope sparsity penalty. */
  double lambda_difference; /**< Nonnegative adjacent-difference penalty. */
  const double* weights;    /**< Positive finite case weights, or NULL. */
  size_t weight_count;      /**< Number of weights (0 for unit weights). */
  size_t max_iterations;    /**< Maximum accepted proximal updates (default 10000). */
  double tolerance;         /**< Relative stationarity tolerance (default 1e-8). */
} datamunge_stats_FusedLassoOptions;

/** @brief A maximal run of equal slopes (C++ FusedLassoSegment). */
typedef struct datamunge_stats_FusedLassoSegment {
  size_t begin; /**< First column, inclusive. */
  size_t end;   /**< One past the last column. */
  double level; /**< Common slope. */
} datamunge_stats_FusedLassoSegment;

/** @brief Scalar part of a fused lasso fit (C++ FusedLassoFit without its vectors). */
typedef struct datamunge_stats_FusedLassoFit {
  double intercept;    /**< Unpenalized intercept. */
  double objective;    /**< Half the weighted mean squared error plus both penalties. */
  double kkt_residual; /**< Smallest uniform slack admitting a stationarity certificate. */
  size_t iterations;   /**< Accepted proximal updates. */
  int converged;       /**< Whether the tolerance was met. */
  size_t segment_count; /**< Number of segments written. */
} datamunge_stats_FusedLassoFit;

/** @brief The C++ defaults: no penalties, unit weights, 10000 iterations, tolerance 1e-8. */
DATAMUNGE_C_API datamunge_stats_FusedLassoOptions datamunge_stats_FusedLassoOptions_default(void);

/** @brief Fits the fused lasso by accelerated proximal descent (Condat's 1-D TV prox).
 *  @param design n x d predictors.  @param response n responses.  @param n_response Their count.
 *  @param options Options (NULL for the defaults).  @param fit Receives the scalars.
 *  @param coefficients Caller buffer of d slopes.  @param segments Caller buffer of d segments.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("fused lasso: invalid data or solver controls"), a
 *          penalized least-squares error (DATAMUNGE_OVERFLOW, DATAMUNGE_RUNTIME_ERROR) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fused_lasso(datamunge_cmat_f64 design, const double* response,
                                                             size_t n_response,
                                                             const datamunge_stats_FusedLassoOptions* options,
                                                             datamunge_stats_FusedLassoFit* fit, double* coefficients,
                                                             datamunge_stats_FusedLassoSegment* segments);

/** @brief Predictions intercept + design * coefficients on finite rows (design.rows values into @p out).
 *  @return DATAMUNGE_OK or the penalized least-squares prediction error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fused_lasso_predict(datamunge_cmat_f64 design,
                                                                     const double* coefficients, size_t count,
                                                                     double intercept, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FUSED_LASSO_H */
