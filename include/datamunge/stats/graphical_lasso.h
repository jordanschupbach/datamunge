/** @file graphical_lasso.h
 *  @brief Graphical lasso: sparse Gaussian precision by exact component screening and ADMM on
 *         standardized covariances, with conditional-dependence edges.
 *
 *  The off-diagonal penalty is applied in the units of the covariance (standardized internally);
 *  arithmetic is in long double. Each independent component (Witten, Friedman and Simon 2011)
 *  is solved separately.
 *
 *  C++: datamunge/stats/graphical_lasso.hpp wraps this API.
 *
 *  Reference: J. Friedman, T. Hastie and R. Tibshirani (2008), Sparse inverse covariance
 *  estimation with the graphical lasso, Biostatistics 9(3).
 */
#ifndef DATAMUNGE_STATS_GRAPHICAL_LASSO_H
#define DATAMUNGE_STATS_GRAPHICAL_LASSO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Solver controls. */
typedef struct datamunge_stats_GraphicalLassoOptions {
  size_t max_iterations; /**< Positive iteration limit per component (default 2000). */
  double tolerance;      /**< Standardized optimality tolerance in (0, 1) (default 1e-8). */
} datamunge_stats_GraphicalLassoOptions;

/** @brief A nonzero off-diagonal precision entry. */
typedef struct datamunge_stats_GraphicalLassoEdge {
  size_t first;               /**< Smaller column index. */
  size_t second;              /**< Larger column index. */
  double partial_correlation; /**< -Theta_jk / sqrt(Theta_jj Theta_kk). */
} datamunge_stats_GraphicalLassoEdge;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_GraphicalLassoResult_free()). */
typedef struct datamunge_stats_GraphicalLassoResult {
  double* precision;                        /**< p x p row-major sparse precision. */
  double* covariance;                       /**< p x p row-major inverse of the precision. */
  size_t p;                                 /**< Variables. */
  datamunge_stats_GraphicalLassoEdge* edges; /**< Edges sorted by (first, second). */
  size_t edge_count;                        /**< Number of edges. */
  size_t iterations;                        /**< Largest iteration count over components. */
  double objective;                         /**< tr(S Theta) - log det Theta + penalty |Theta|_off. */
  double max_kkt_violation;                 /**< Largest standardized optimality violation. */
  int converged;                            /**< Nonzero when the violation is within tolerance. */
} datamunge_stats_GraphicalLassoResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_GraphicalLassoOptions datamunge_stats_graphical_lasso_defaults(void);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_GraphicalLassoResult_free(datamunge_stats_GraphicalLassoResult* result);

/** @brief Fits from an empirical covariance.
 *  @param covariance Finite symmetric PSD p x p covariance with positive diagonal.
 *  @param penalty Nonnegative penalty in covariance units.
 *  @param options Controls.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_INVALID_ARGUMENT (shape, nonfinite, asymmetric, controls), DATAMUNGE_DOMAIN_ERROR
 *          (indefinite, zero variance, singular with zero penalty), DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_RUNTIME_ERROR (eigensolver), DATAMUNGE_OVERFLOW (reporting range), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_graphical_lasso(datamunge_cmat_f64 covariance, double penalty,
                                                                 const datamunge_stats_GraphicalLassoOptions* options,
                                                                 datamunge_stats_GraphicalLassoResult* out);

/** @brief Fits from observations (columns centred, scatter divided by the row count).
 *  @param observations n x p finite data, n >= 2.
 *  @param penalty Nonnegative penalty in covariance units.
 *  @param options Controls.
 *  @param out Receives the fit.
 *  @return As datamunge_stats_graphical_lasso(), plus the empirical covariance errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_graphical_lasso(
    datamunge_cmat_f64 observations, double penalty, const datamunge_stats_GraphicalLassoOptions* options,
    datamunge_stats_GraphicalLassoResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GRAPHICAL_LASSO_H */
