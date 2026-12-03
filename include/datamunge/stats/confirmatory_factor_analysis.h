/** @file confirmatory_factor_analysis.h
 *  @brief Maximum likelihood confirmatory factor analysis from an empirical covariance, with fixed
 *         and free loading, latent covariance and residual covariance entries.
 *
 *  C++: datamunge/stats/confirmatory_factor_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONFIRMATORY_FACTOR_ANALYSIS_H
#define DATAMUNGE_STATS_CONFIRMATORY_FACTOR_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One model matrix: values (fixed entries or starts) and a 0/1 free-entry mask (0 x 0 fixes
 *  every entry). */
typedef struct datamunge_stats_CFAParameters {
  datamunge_cmat_f64 values;      /**< Values in original measurement units. */
  datamunge_cmat_u8 free_entries; /**< One to estimate an entry, zero to fix it. */
} datamunge_stats_CFAParameters;

/** @brief Model specification. */
typedef struct datamunge_stats_CFASpecification {
  datamunge_stats_CFAParameters loadings;            /**< p x k loadings. */
  datamunge_stats_CFAParameters factor_covariance;   /**< k x k latent covariance (symmetric mask). */
  datamunge_stats_CFAParameters residual_covariance; /**< p x p residual covariance (symmetric mask). */
} datamunge_stats_CFASpecification;

/** @brief Optimizer outcome (matches datamunge::stats::CFAStatus). */
typedef enum datamunge_stats_CFAStatus {
  DATAMUNGE_STATS_CFA_CONVERGED = 0,        /**< Score met tolerance or every parameter was fixed. */
  DATAMUNGE_STATS_CFA_ITERATION_LIMIT = 1,  /**< Accepted updates reached the limit. */
  DATAMUNGE_STATS_CFA_NUMERICAL_FAILURE = 2 /**< No further numerically useful step. */
} datamunge_stats_CFAStatus;

/** @brief Controls (C++ defaults: 600, 1e-9). */
typedef struct datamunge_stats_CFAOptions {
  size_t max_iterations; /**< Positive accepted-update limit per starting point. */
  double tolerance;      /**< Absolute score tolerance in (0, 1). */
} datamunge_stats_CFAOptions;

/** @brief Fit (row-major arrays library-allocated; release with datamunge_stats_CFAFit_clear()). */
typedef struct datamunge_stats_CFAFit {
  size_t p;                     /**< Observed variables. */
  size_t k;                     /**< Factors. */
  double* loadings;             /**< p x k loadings. */
  double* factor_covariance;    /**< k x k latent covariance. */
  double* residual_covariance;  /**< p x p residual covariance. */
  double* implied_covariance;   /**< p x p model covariance. */
  double* covariance_residuals; /**< p x p empirical minus implied covariance. */
  double discrepancy;           /**< Likelihood-ratio discrepancy per observation. */
  size_t degrees_of_freedom;    /**< Distinct covariance entries minus free parameters. */
  int status;                   /**< A datamunge_stats_CFAStatus. */
} datamunge_stats_CFAFit;

/** @brief Releases @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_CFAFit_clear(datamunge_stats_CFAFit* fit);

/** @brief Fits the model to @p empirical_covariance (p x p).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("confirmatory factor analysis: invalid model
 *          dimensions, loadings or controls", "...: invalid covariance shape or values", "...: covariance
 *          must be symmetric", "...: starting covariances must be positive definite", "...: invalid
 *          free-entry mask", "...: covariance mask must be symmetric"); DATAMUNGE_DOMAIN_ERROR ("...:
 *          nonpositive empirical variance", "...: empirical covariance is singular", "...: more parameters
 *          than distinct covariance entries", "...: model covariance Jacobian is rank deficient", "...:
 *          fitted model is locally unidentified"); DATAMUNGE_LENGTH_ERROR ("...: dense workspace exceeds
 *          storage capacity"); DATAMUNGE_RUNTIME_ERROR ("...: identification factorization failed", "...: no
 *          feasible model covariance found"); DATAMUNGE_OVERFLOW ("...: result exceeds the finite
 *          reporting range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_confirmatory_factor_analysis(
    datamunge_cmat_f64 empirical_covariance, const datamunge_stats_CFASpecification* specification,
    const datamunge_stats_CFAOptions* options, datamunge_stats_CFAFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONFIRMATORY_FACTOR_ANALYSIS_H */
