/** @file group_lasso.h
 *  @brief Sparse group lasso paths for least squares with nonoverlapping predictor groups.
 *
 *  C++: datamunge/stats/group_lasso.hpp (GroupLassoOptions, GroupLassoFit) wraps this API.
 */
#ifndef DATAMUNGE_STATS_GROUP_LASSO_H
#define DATAMUNGE_STATS_GROUP_LASSO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Penalty path and solver controls (C++ GroupLassoOptions). */
typedef struct datamunge_stats_GroupLassoOptions {
  double alpha;                /**< Fraction of the penalty on individual slopes in [0, 1]. */
  const double* lambdas;       /**< Strictly decreasing nonnegative penalties, or NULL for an automatic path. */
  size_t lambda_count;         /**< Number of lambdas. */
  size_t path_length;          /**< Automatic path length (default 40). */
  double lambda_min_ratio;     /**< Smallest / largest automatic lambda (default 0.01). */
  int standardize;             /**< Scale centered columns (default 1). */
  const double* weights;       /**< Positive case weights, or NULL. */
  size_t weight_count;         /**< Number of case weights. */
  const double* group_weights; /**< Positive group multipliers in ascending label order, or NULL. */
  size_t group_weight_count;   /**< Number of group weights. */
  size_t max_iterations;       /**< Accepted proximal steps per path point (default 10000). */
  double tolerance;            /**< Relative stationarity tolerance (default 1e-8). */
} datamunge_stats_GroupLassoOptions;

/** @brief One fit of the path (C++ GroupLassoFit); arrays point into the owning path. */
typedef struct datamunge_stats_GroupLassoFit {
  double lambda;             /**< Penalty strength. */
  double intercept;          /**< Unpenalized intercept. */
  double* coefficients;      /**< Slopes in column order (coefficient_count values). */
  size_t coefficient_count;  /**< Number of slopes. */
  size_t* active_groups;     /**< Ascending labels of groups with a nonzero slope. */
  size_t active_group_count; /**< Number of active groups. */
  double objective;          /**< Half the weighted mean squared residual plus the penalty. */
  double kkt_residual;       /**< Largest stationarity residual. */
  size_t iterations;         /**< Accepted proximal steps. */
  int converged;             /**< Whether the tolerance was met. */
} datamunge_stats_GroupLassoFit;

/** @brief A library-allocated path, released by datamunge_stats_GroupLassoPath_clear(). */
typedef struct datamunge_stats_GroupLassoPath {
  datamunge_stats_GroupLassoFit* fits; /**< Fits in decreasing lambda order. */
  size_t count;                        /**< Number of fits. */
  double* coefficient_storage;         /**< Storage behind every fit's coefficients. */
  size_t* group_storage;               /**< Storage behind every fit's active groups. */
} datamunge_stats_GroupLassoPath;

/** @brief The C++ defaults (alpha 0, automatic 40-point path to ratio 0.01, standardized, 10000
 *         iterations, tolerance 1e-8). */
DATAMUNGE_C_API datamunge_stats_GroupLassoOptions datamunge_stats_GroupLassoOptions_default(void);

/** @brief Releases the path's storage and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_GroupLassoPath_clear(datamunge_stats_GroupLassoPath* path);

/** @brief Fits the warm-started sparse group lasso path.
 *  @param design n x d predictors.  @param response n responses.  @param n_response Their count.
 *  @param groups d group labels.  @param n_groups Their count.  @param options Options (NULL for defaults).
 *  @param path Receives the path (left empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("group lasso: invalid data or path controls",
 *          "group lasso: expected one penalty weight per distinct group"), a penalized least-squares error
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_group_lasso_path(datamunge_cmat_f64 design, const double* response,
                                                                  size_t n_response, const size_t* groups,
                                                                  size_t n_groups,
                                                                  const datamunge_stats_GroupLassoOptions* options,
                                                                  datamunge_stats_GroupLassoPath* path);

/** @brief Predictions intercept + design * coefficients on finite rows (design.rows values into @p out).
 *  @return DATAMUNGE_OK or the penalized least-squares prediction error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_group_lasso_predict(datamunge_cmat_f64 design,
                                                                     const double* coefficients, size_t count,
                                                                     double intercept, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GROUP_LASSO_H */
