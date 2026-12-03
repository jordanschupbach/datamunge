/** @file conditional_logistic.h
 *  @brief Exact conditional logistic regression for matched case-control strata (stratum
 *         intercepts eliminated by conditioning on the number of cases per stratum).
 *
 *  C++: datamunge/stats/conditional_logistic.hpp wraps this API.
 *
 *  Reference: N. E. Breslow and N. E. Day (1980), Statistical Methods in Cancer Research I,
 *  IARC, chapter 7; D. W. Hosmer and S. Lemeshow (2000), Applied Logistic Regression, ch. 7.
 */
#ifndef DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_H
#define DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping diagnostic (C++ ConditionalLogisticStatus). */
typedef enum datamunge_stats_ConditionalLogisticStatus {
  DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_CONVERGED = 0,        /**< The Newton step met tolerance. */
  DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_ITERATION_LIMIT = 1,  /**< All updates used. */
  DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_SEPARATED = 2,        /**< A likelihood recession direction. */
  DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_NUMERICAL_FAILURE = 3 /**< Information lost rank or the search stalled. */
} datamunge_stats_ConditionalLogisticStatus;

/** @brief Iteration controls (C++ ConditionalLogisticOptions). */
typedef struct datamunge_stats_ConditionalLogisticOptions {
  size_t max_iterations; /**< Maximum accepted Newton updates (default 100). */
  double tolerance;      /**< Newton step tolerance in (0, 1) (default 1e-8). */
} datamunge_stats_ConditionalLogisticOptions;

/** @brief Fit (C++ ConditionalLogisticResult). Arrays are library-allocated; release them with
 *         datamunge_stats_ConditionalLogisticResult_clear(). */
typedef struct datamunge_stats_ConditionalLogisticResult {
  double* coefficients;           /**< p log-odds coefficients. */
  size_t p;                       /**< Number of coefficients. */
  double* covariance;             /**< p x p row-major inverse information when converged, else NULL. */
  double* fitted_probabilities;   /**< n conditional case probabilities in row order. */
  size_t n;                       /**< Number of rows. */
  double log_likelihood;          /**< Conditional log likelihood. */
  double null_log_likelihood;     /**< At zero coefficients. */
  size_t informative_strata;      /**< Strata with both cases and controls. */
  size_t iterations;              /**< Accepted Newton updates. */
  datamunge_stats_ConditionalLogisticStatus status; /**< Stopping diagnostic. */
} datamunge_stats_ConditionalLogisticResult;

/** @brief The default options (100 iterations, tolerance 1e-8). */
DATAMUNGE_C_API datamunge_stats_ConditionalLogisticOptions datamunge_stats_ConditionalLogisticOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_ConditionalLogisticResult_clear(datamunge_stats_ConditionalLogisticResult* result);

/** @brief Fits conditional logistic regression.
 *  @param predictors n x p design.  @param cases n values in {0, 1}.  @param strata n labels.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("conditional_logistic: invalid design, cases,
 *          strata, or controls", "conditional_logistic: no mixed strata or a constant within-stratum
 *          predictor", "conditional_logistic: predictor design is aliased within strata");
 *          DATAMUNGE_LENGTH_ERROR ("conditional_logistic: probability table exceeds capacity");
 *          DATAMUNGE_OVERFLOW ("conditional_logistic: result exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_conditional_logistic(
    datamunge_cmat_f64 predictors, const double* cases, size_t n_cases, const int64_t* strata, size_t n_strata,
    const datamunge_stats_ConditionalLogisticOptions* options, datamunge_stats_ConditionalLogisticResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_H */
