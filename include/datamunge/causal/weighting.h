/** @file weighting.h
 *  @brief Entropy balancing weights and weighted treatment effects.
 *
 *  C++: datamunge/causal/weighting.hpp wraps this API.
 */
#ifndef DATAMUNGE_CAUSAL_WEIGHTING_H
#define DATAMUNGE_CAUSAL_WEIGHTING_H

#include <datamunge/causal/balance.h>

DATAMUNGE_C_BEGIN

/** @brief Population whose covariate moments the weights target.
 *  @par Example
 *  @code
 *  const datamunge_causal_WeightingEstimand target = DATAMUNGE_CAUSAL_WEIGHTING_ATE;
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
typedef enum datamunge_causal_WeightingEstimand {
  DATAMUNGE_CAUSAL_WEIGHTING_ATT, /**< Reweight controls to the treated moments. */
  DATAMUNGE_CAUSAL_WEIGHTING_ATC, /**< Reweight treated units to the control moments. */
  DATAMUNGE_CAUSAL_WEIGHTING_ATE  /**< Reweight both arms to the whole sample. */
} datamunge_causal_WeightingEstimand;

/** @brief Options for entropy balancing.
 *  @par Example
 *  @code
 *  datamunge_causal_EntropyBalanceOptions options = datamunge_causal_EntropyBalanceOptions_default();
 *  options.moments = 2;
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
typedef struct datamunge_causal_EntropyBalanceOptions {
  datamunge_causal_WeightingEstimand estimand; /**< Target population (default ATT). */
  size_t moments;                 /**< 1 balances means (default); 2 also balances squares of non-binary covariates. */
  datamunge_cvec_f64 base_weights; /**< Borrowed positive design weights, or empty for unit weights. */
  double tolerance;              /**< Relative constraint tolerance (default 1e-10). */
  size_t max_iterations;         /**< Newton iteration limit per reweighted group (default 200). */
} datamunge_causal_EntropyBalanceOptions;

/** @brief Entropy weights and before/after balance, owned by the result.
 *  @par Example
 *  @code
 *  datamunge_causal_EntropyBalanceResult result = {0};
 *  datamunge_causal_EntropyBalanceResult_clear(&result);
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
typedef struct datamunge_causal_EntropyBalanceResult {
  size_t size;                             /**< Number of unit weights. */
  double* weights;                         /**< Weights preserve each reweighted group's base-weight total. */
  double effective_sample_size[2];         /**< Kish effective sizes in control, treated order. */
  double max_weight_share;                 /**< Largest single weight as a share of its arm's total. */
  datamunge_causal_CovariateBalance before; /**< Balance with the base weights. */
  datamunge_causal_CovariateBalance after;  /**< Balance with the estimated weights. */
  size_t iterations;                       /**< Total Newton iterations across reweighted groups. */
  int converged;                           /**< True when each reweighted group met the tolerance. */
} datamunge_causal_EntropyBalanceResult;

/** @brief Provides the ATT defaults.
 *  @return One moment, unit weights, tolerance 1e-10 and 200 iterations per group.
 *  @par Example
 *  @code
 *  datamunge_causal_EntropyBalanceOptions options = datamunge_causal_EntropyBalanceOptions_default();
 *  options.estimand = DATAMUNGE_CAUSAL_WEIGHTING_ATC;
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
DATAMUNGE_C_API datamunge_causal_EntropyBalanceOptions datamunge_causal_EntropyBalanceOptions_default(void);

/** @brief Frees a result's arrays and zeroes its fields.
 *  @param result Zero-initialized or owned result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_EntropyBalanceResult result = {0};
 *  datamunge_causal_EntropyBalanceResult_clear(&result);
 *  @endcode
 *  @see datamunge_causal_entropy_balance
 */
DATAMUNGE_C_API void datamunge_causal_EntropyBalanceResult_clear(datamunge_causal_EntropyBalanceResult* result);

/** @brief Calibrates each reweighted group to the target covariate moments using the raking distance.
 *
 *  Damped Newton steps use centered, scaled moment constraints. Nonconvergence is
 *  reported in the result when a fit can be returned without meeting the tolerance.
 *  @param treatment Binary indicators with both arms represented.
 *  @param covariates Finite covariates, one row per unit and at least one column.
 *  @param options Target population, moments, borrowed base weights and solver controls. NULL uses defaults.
 *  @param out Receives an owned result on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid data or settings, DATAMUNGE_NO_MEMORY,
 *  DATAMUNGE_LENGTH_ERROR for an oversized design, or DATAMUNGE_RUNTIME_ERROR for dependent constraints.
 *  @par Example
 *  @code
 *  const int32_t a[] = {1, 1, 1, 0, 0, 0};
 *  const double x[] = {1, 2, 3, 2, 4, 6};
 *  datamunge_causal_EntropyBalanceResult result = {0};
 *  datamunge_causal_entropy_balance(datamunge_cvec_i32_of(a, 6),
 *      datamunge_cmat_f64_of(x, 6, 1), NULL, &result);
 *  datamunge_causal_EntropyBalanceResult_clear(&result);
 *  @endcode
 *  @par References
 *  - J. Hainmueller (2012). Entropy balancing for causal effects. Political Analysis 20(1), 25-46.
 *    doi:10.1093/pan/mpr025
 *  - Q. Zhao and D. Percival (2017). Entropy balancing is doubly robust. Journal of Causal Inference
 *    5(1). doi:10.1515/jci-2016-0010
 *  @see datamunge_stats_calibrate_weights, datamunge_causal_covariate_balance
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_entropy_balance(
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
    const datamunge_causal_EntropyBalanceOptions* options, datamunge_causal_EntropyBalanceResult* out);

/** @brief Fits a covariate-adjusted weighted treatment contrast with an HC0 standard error.
 *
 *  Fits an intercept, treatment, and centered and scaled covariates by weighted least squares.
 *  Inference treats weights as fixed, as in lm_weightit with HC0.
 *  @param outcome Outcomes, finite on positive-weight units.
 *  @param treatment Indicators equal to 0 or 1 on positive-weight units.
 *  @param weights Finite nonnegative unit weights. Zero excludes a unit.
 *  @param covariates Finite adjustment covariates with one row per unit, including excluded units.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives the effect and t inference on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs or too few units,
 *  DATAMUNGE_RUNTIME_ERROR for deficient rank, DATAMUNGE_NO_MEMORY, DATAMUNGE_LENGTH_ERROR for an
 *  oversized design, or a status from the Student t distribution.
 *  @par Example
 *  @code
 *  const int32_t a[] = {1, 1, 1, 0, 0, 0};
 *  const double y[] = {2, 3, 5, 1, 1, 3}, x[] = {1, 2, 3, 1, 2, 3}, w[] = {1, 1, 1, 1, 1, 1};
 *  datamunge_causal_MatchedEffect effect;
 *  datamunge_causal_weighted_effect_adjusted(datamunge_cvec_f64_of(y, 6), datamunge_cvec_i32_of(a, 6),
 *      datamunge_cvec_f64_of(w, 6), datamunge_cmat_f64_of(x, 6, 1), 0.95, &effect);
 *  @endcode
 *  @see datamunge_causal_weighted_contrast, datamunge_causal_entropy_balance
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_weighted_effect_adjusted(
    datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment, datamunge_cvec_f64 weights,
    datamunge_cmat_f64 covariates, double confidence, datamunge_causal_MatchedEffect* out);

DATAMUNGE_C_END

#endif
