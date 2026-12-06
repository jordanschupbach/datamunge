/** @file balance.h
 *  @brief Covariate balance and robust contrasts for matched or weighted samples.
 *
 *  C++: datamunge/causal/matching.hpp and weighting.hpp wrap this API.
 */
#ifndef DATAMUNGE_CAUSAL_BALANCE_H
#define DATAMUNGE_CAUSAL_BALANCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Per-covariate balance diagnostics. Array storage is owned by the result.
 *  @par Example
 *  @code
 *  datamunge_causal_CovariateBalance balance = {0};
 *  datamunge_causal_CovariateBalance_clear(&balance);
 *  @endcode
 *  @see datamunge_causal_covariate_balance
 */
typedef struct datamunge_causal_CovariateBalance {
  size_t size;                     /**< Number of covariates in each array. */
  double* treated_mean;            /**< Weighted treated mean. */
  double* control_mean;            /**< Weighted control mean. */
  double* standardized_difference; /**< Difference in means divided by the reference SD, or NaN. */
  double* variance_ratio;          /**< Weighted treated over control variance, or NaN for binary covariates. */
  double* ecdf_max;                /**< Maximum distance between the weighted empirical CDFs. */
} datamunge_causal_CovariateBalance;

/** @brief Weighted treatment contrast with Student t inference.
 *  @par Example
 *  @code
 *  const datamunge_causal_MatchedEffect effect = {.estimate = 3.5};
 *  @endcode
 *  @see datamunge_causal_weighted_contrast
 */
typedef struct datamunge_causal_MatchedEffect {
  double estimate;       /**< Weighted treated-minus-control contrast or adjusted treatment coefficient. */
  double standard_error; /**< Sandwich standard error. */
  double df;             /**< Positive-weight units minus regression parameters. */
  double p_value;        /**< Two-sided t p-value. */
  double lower;          /**< Lower confidence limit. */
  double upper;          /**< Upper confidence limit. */
} datamunge_causal_MatchedEffect;

/** @brief Releases a balance result and zeroes its fields.
 *  @param result Zero-initialized or owned result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_CovariateBalance balance = {0};
 *  datamunge_causal_CovariateBalance_clear(&balance);
 *  @endcode
 *  @see datamunge_causal_covariate_balance
 */
DATAMUNGE_C_API void datamunge_causal_CovariateBalance_clear(datamunge_causal_CovariateBalance* result);

/** @brief Computes weighted means, standardized differences, variance ratios and CDF distances.
 *
 *  Empirical CDF differences are evaluated after all tied values, accumulated in row order.
 *  Binary columns use
 *  sqrt(p(1-p)) as the default reference SD. Other columns use the unweighted sample SD.
 *  @param treatment Binary indicators with both arms present.
 *  @param covariates Finite data with a row per unit. A zero-column matrix is allowed.
 *  @param weights Finite nonnegative unit weights, or empty for unit weights. Each arm needs positive total.
 *  @param reference_sd One denominator per covariate, or empty to use the full treated arm.
 *  @param out Receives owned arrays on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const int32_t treatment[] = {1, 1, 0, 0};
 *  const double x[] = {1, 3, 1, 3};
 *  datamunge_causal_CovariateBalance balance = {0};
 *  datamunge_causal_covariate_balance(datamunge_cvec_i32_of(treatment, 4),
 *      datamunge_cmat_f64_of(x, 4, 1), (datamunge_cvec_f64){0},
 *      (datamunge_cvec_f64){0}, &balance);
 *  datamunge_causal_CovariateBalance_clear(&balance);
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_covariate_balance(
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates, datamunge_cvec_f64 weights,
    datamunge_cvec_f64 reference_sd, datamunge_causal_CovariateBalance* out);

/** @brief Computes a weighted difference of means with a unit-level or clustered sandwich SE.
 *
 *  Computes HC0 by default, or HC1 with the cluster factor G/(G-1) when clusters
 *  are supplied. The t interval uses the number of positive-weight units minus two.
 *  @param outcome Numeric outcomes, finite on positive-weight units.
 *  @param treatment Binary indicators on positive-weight units.
 *  @param weights Finite nonnegative unit weights, with both arms represented after excluding zeros.
 *  @param clusters Cluster indices smaller than the number of units, or empty for unit-level inference.
 *  @param small_sample Nonzero to apply the HC1 correction.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives the effect and inference on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs or too few units,
 *  DATAMUNGE_NO_MEMORY, or an error from the Student t distribution.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 4, 6}, w[] = {1, 1, 1, 1};
 *  const int32_t a[] = {0, 0, 1, 1};
 *  datamunge_causal_MatchedEffect effect;
 *  datamunge_causal_weighted_contrast(datamunge_cvec_f64_of(y, 4), datamunge_cvec_i32_of(a, 4),
 *      datamunge_cvec_f64_of(w, 4), (datamunge_cvec_sz){0}, 0, 0.95, &effect);
 *  @endcode
 *  @par References
 *  - H. White (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for
 *    heteroskedasticity. Econometrica 48(4), 817-838. doi:10.2307/1912934
 *  @see datamunge_causal_weighted_effect_adjusted
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_weighted_contrast(
    datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment, datamunge_cvec_f64 weights,
    datamunge_cvec_sz clusters, int small_sample, double confidence, datamunge_causal_MatchedEffect* out);

DATAMUNGE_C_END

#endif
