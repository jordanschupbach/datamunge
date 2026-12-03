/** @file variance_components.h
 *  @brief Gaussian variance-components models y = X beta + sum_b Z_b u_b + e fitted by (restricted)
 *         maximum likelihood over log1p variance ratios with a safeguarded quasi-Newton search.
 *
 *  C++: datamunge/stats/variance_components.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_VARIANCE_COMPONENTS_H
#define DATAMUNGE_STATS_VARIANCE_COMPONENTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Optimization outcome. */
typedef enum datamunge_stats_VarianceComponentsStatus {
  DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED = 0,        /**< Interior fit met tolerance. */
  DATAMUNGE_STATS_VARIANCE_COMPONENTS_BOUNDARY = 1,         /**< Converged with a zero component variance. */
  DATAMUNGE_STATS_VARIANCE_COMPONENTS_ITERATION_LIMIT = 2,  /**< Update limit reached. */
  DATAMUNGE_STATS_VARIANCE_COMPONENTS_NUMERICAL_FAILURE = 3 /**< Line search or conditioning failure. */
} datamunge_stats_VarianceComponentsStatus;

/** @brief Fitting controls (C++ VarianceComponentsOptions). */
typedef struct datamunge_stats_VarianceComponentsOptions {
  int reml;              /**< Restricted ML (default 1); 0 for full ML. */
  size_t max_iterations; /**< Accepted updates per start (default 200). */
  double tolerance;      /**< Projected score tolerance (default 1e-9). */
} datamunge_stats_VarianceComponentsOptions;

/** @brief Fit (C++ VarianceComponentsFit); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_VarianceComponentsFit {
  size_t p;                  /**< Number of fixed effects. */
  double* coefficients;      /**< Fixed effects in design order. */
  double* covariance;        /**< p x p row-major fixed-effect covariance. */
  size_t blocks;             /**< Number of random blocks. */
  double* variances;         /**< Random coefficient variance per block. */
  double residual_variance;  /**< Residual variance. */
  size_t* effect_counts;     /**< Columns of each random design. */
  double** effects;          /**< Conditional random-effect modes per block. */
  size_t n;                  /**< Number of observations. */
  double* fitted;            /**< Training means including random effects. */
  double log_likelihood;     /**< Maximized (restricted) log likelihood. */
  datamunge_stats_VarianceComponentsStatus status; /**< Optimization outcome. */
  int reml;                  /**< Whether the fit is REML. */
} datamunge_stats_VarianceComponentsFit;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_VarianceComponentsOptions datamunge_stats_VarianceComponentsOptions_default(void);
/** @brief Releases the fit arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_VarianceComponentsFit_clear(datamunge_stats_VarianceComponentsFit* fit);

/** @brief Fits a variance-components model.
 *  @param random_designs random_count n x q_b designs (at least one).
 *  @param options Controls, or NULL for the defaults.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, LENGTH_ERROR, RUNTIME_ERROR (no usable fit), OVERFLOW or
 *          NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_variance_components(
    datamunge_cmat_f64 fixed_design, const double* response, size_t response_size, const datamunge_cmat_f64* random_designs,
    size_t random_count, const datamunge_stats_VarianceComponentsOptions* options,
    datamunge_stats_VarianceComponentsFit* out);

/** @brief Predicts X beta + sum_b Z_b u_b (random_count 0 omits random effects).
 *  @param coefficients p fixed effects.
 *  @param effects blocks effect arrays with effect_counts sizes.
 *  @param out fixed_design.rows predictions.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_variance_components_predict(
    const double* coefficients, size_t p, const double* const* effects, const size_t* effect_counts, size_t blocks,
    datamunge_cmat_f64 fixed_design, const datamunge_cmat_f64* random_designs, size_t random_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_VARIANCE_COMPONENTS_H */
