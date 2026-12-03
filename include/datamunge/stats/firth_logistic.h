/** @file firth_logistic.h
 *  @brief Firth's bias-reduced (Jeffreys-penalized) binomial logistic regression with penalized
 *         profile-likelihood intervals.
 *
 *  C++: datamunge/stats/firth_logistic.hpp wraps this API (datamunge::stats::firth_logistic).
 *
 *  Reference: D. Firth (1993), Bias reduction of maximum likelihood estimates, Biometrika 80(1),
 *  27-38; G. Heinze and M. Schemper (2002), A solution to the problem of separation in logistic
 *  regression, Statistics in Medicine 21, 2409-2419.
 */
#ifndef DATAMUNGE_STATS_FIRTH_LOGISTIC_H
#define DATAMUNGE_STATS_FIRTH_LOGISTIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/profile_likelihood.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls (C++ defaults: unit trials and weights, 300, 1e-8, intervals, 0.95). */
typedef struct datamunge_stats_FirthLogisticOptions {
  const double* trials;    /**< Positive integer trials per row, or NULL for one trial per row. */
  size_t trials_size;      /**< Length of trials (0 when NULL). */
  const double* weights;   /**< Positive finite case weights, or NULL for unit weights. */
  size_t weights_size;     /**< Length of weights (0 when NULL). */
  size_t max_iterations;   /**< Iteration limit for the main fit and each profile fit. */
  double tolerance;        /**< Adjusted-score tolerance scaled by marginal information, in (0, 1). */
  int profile_intervals;   /**< Nonzero to compute penalized likelihood-ratio intervals. */
  double confidence_level; /**< Level of the pointwise intervals, in (0, 1). */
} datamunge_stats_FirthLogisticOptions;

/** @brief Fit (arrays library-allocated; release with datamunge_stats_FirthLogisticResult_clear()). */
typedef struct datamunge_stats_FirthLogisticResult {
  size_t p;                        /**< Coefficients. */
  size_t n;                        /**< Rows. */
  double* coefficients;            /**< p coefficients in design-column order. */
  double* covariance;              /**< p x p row-major inverse Fisher information at the penalized fit. */
  double* fitted;                  /**< n success probabilities. */
  double penalized_log_likelihood; /**< Log-likelihood kernel plus half log determinant of information. */
  datamunge_stats_ProfileLikelihoodInterval* intervals; /**< interval_count profile intervals. */
  size_t interval_count;           /**< p when intervals were requested, else 0. */
} datamunge_stats_FirthLogisticResult;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_FirthLogisticResult_clear(datamunge_stats_FirthLogisticResult* r);

/** @brief Firth logistic regression of @p successes on @p design.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("firth_logistic: invalid model shape or options",
 *          "firth_logistic: design is rank deficient", "firth_logistic: invalid counts or weights",
 *          "firth_logistic: design is numerically rank deficient at initialization", or a profile
 *          search error); DATAMUNGE_RUNTIME_ERROR ("firth_logistic: adjusted scoring could not find a
 *          stationary point", "firth_logistic: iteration budget exhausted", "firth_logistic: cannot
 *          initialize a nuisance fit for this profile value", "firth_logistic: profiling repeatedly found
 *          a higher likelihood"); DATAMUNGE_DOMAIN_ERROR (profile search); DATAMUNGE_OVERFLOW
 *          ("firth_logistic: result exceeds finite double range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_firth_logistic(datamunge_cmat_f64 design, const double* successes,
                                                               size_t successes_size,
                                                               const datamunge_stats_FirthLogisticOptions* options,
                                                               datamunge_stats_FirthLogisticResult* out);

/** @brief Success probabilities at @p design (design.rows values into @p out).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("firth_logistic: invalid prediction design or
 *          coefficients"); DATAMUNGE_OVERFLOW ("firth_logistic: nonfinite query linear predictor"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_firth_logistic_predict(const double* coefficients, size_t p,
                                                                       datamunge_cmat_f64 design, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FIRTH_LOGISTIC_H */
