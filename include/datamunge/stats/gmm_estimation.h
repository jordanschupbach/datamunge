/** @file gmm_estimation.h
 *  @brief Generalized method of moments: one-step, two-step and iterated estimators with
 *         Gauss-Newton minimisation, sandwich or efficient covariance and Hansen's J test.
 *
 *  C++: datamunge/stats/gmm_estimation.hpp wraps this API (datamunge::stats::generalized_method_of_moments).
 *
 *  Reference: L. P. Hansen (1982), Large sample properties of generalized method of moments
 *  estimators, Econometrica 50(4), 1029-1054.
 */
#ifndef DATAMUNGE_STATS_GMM_ESTIMATION_H
#define DATAMUNGE_STATS_GMM_ESTIMATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Weighting scheme (matches datamunge::stats::GmmEstimator). */
typedef enum datamunge_stats_GmmEstimator {
  DATAMUNGE_STATS_GMM_ONE_STEP = 0, /**< Initial weights only. */
  DATAMUNGE_STATS_GMM_TWO_STEP = 1, /**< Re-estimate once with W = S(theta_1)^{-1}. */
  DATAMUNGE_STATS_GMM_ITERATED = 2  /**< Update W until the estimate stops changing. */
} datamunge_stats_GmmEstimator;

/** @brief Moment callbacks. A matrix exposed through @p out stays valid until the next call of
 *  either callback. A failure status ends the estimation, except that during the step-halving
 *  line search a runtime-class status (DATAMUNGE_RUNTIME_ERROR, OVERFLOW, IO_ERROR, UNSUPPORTED,
 *  UNDERFLOW_ERROR) marks the trial point as outside the domain and shortens the step. */
typedef struct datamunge_stats_GmmMoments {
  /** @brief n x q matrix of per-observation moments at @p theta (@p k values). Required. */
  datamunge_status (*moments)(void* user, const double* theta, size_t k, datamunge_cmat_f64* out);
  /** @brief q x k Jacobian of the mean moments; NULL uses central differences. */
  datamunge_status (*jacobian)(void* user, const double* theta, size_t k, datamunge_cmat_f64* out);
  void* user; /**< Passed to the callbacks. */
} datamunge_stats_GmmMoments;

/** @brief Controls (C++ defaults: two-step, identity, centred, 100, 1e-10, 0.95). */
typedef struct datamunge_stats_GmmOptions {
  int estimator;                      /**< A datamunge_stats_GmmEstimator. */
  datamunge_cmat_f64 initial_weights; /**< q x q first-step weights; 0 x 0 means identity. */
  int centered;                       /**< Nonzero centres the moments when estimating S. */
  size_t max_iterations;              /**< Weight updates of the iterated estimator. */
  double tolerance;                   /**< Relative change in the estimate that ends iteration. */
  double confidence;                  /**< Level of the normal confidence intervals. */
} datamunge_stats_GmmOptions;

/** @brief Estimates (arrays library-allocated; release with datamunge_stats_GmmResult_clear()). */
typedef struct datamunge_stats_GmmResult {
  size_t k;               /**< Parameters. */
  size_t q;               /**< Moments. */
  double* coefficients;   /**< k estimates. */
  double* standard_errors;/**< k standard errors. */
  double* z_values;       /**< k z statistics. */
  double* p_values;       /**< k two-sided normal p-values. */
  double* lower;          /**< k lower confidence limits. */
  double* upper;          /**< k upper confidence limits. */
  double* covariance;     /**< k x k row-major covariance of the estimates. */
  double* weights;        /**< q x q row-major final weights. */
  double* mean_moments;   /**< q mean moments at the estimate. */
  double objective;       /**< gbar' W gbar. */
  double j_statistic;     /**< Hansen's J (0 when exactly identified). */
  double j_p_value;       /**< Upper chi-squared(q - k) p-value (1 when exactly identified). */
  size_t df;              /**< q - k. */
  size_t n;               /**< Observations. */
  size_t steps;           /**< Minimisations performed. */
  int converged;          /**< Nonzero when every minimisation and weight update converged. */
} datamunge_stats_GmmResult;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_GmmResult_clear(datamunge_stats_GmmResult* r);

/** @brief GMM estimate from @p start (@p k values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("generalized_method_of_moments: need a finite
 *          start", "...: bad confidence or tolerance", "...: no moment function", "...: fewer moments
 *          than parameters", "...: need more observations than moments", "...: initial weights must be
 *          q-by-q", "...: initial weights must be positive definite", "...: the moment matrix changed
 *          shape", "...: the Jacobian must be q-by-k"); DATAMUNGE_RUNTIME_ERROR ("...: nonfinite
 *          moments", "...: the moments do not identify theta (singular G'WG)", "...: singular moment
 *          covariance", "...: singular information matrix", "...: singular G'WG"); DATAMUNGE_NO_MEMORY;
 *          or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_generalized_method_of_moments(const datamunge_stats_GmmMoments* moments,
                                                                              const double* start, size_t k,
                                                                              const datamunge_stats_GmmOptions* options,
                                                                              datamunge_stats_GmmResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GMM_ESTIMATION_H */
