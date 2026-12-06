/** @file effects.h
 *  @brief Binary treatment, panel and instrumental-variable effect estimates.
 *  C++: datamunge/causal/effects.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_EFFECTS_H
#define DATAMUNGE_CAUSAL_EFFECTS_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Point estimates and overlap diagnostics for a binary treatment.
 *  @par Example
 *  @code
 *  datamunge_causal_BinaryATE estimate = {0};
 *  @endcode
 *  @see datamunge_causal_binary_ate */
typedef struct datamunge_causal_BinaryATE {
  double difference_in_means; /**< Unadjusted treated-minus-control mean. */
  double g_computation;       /**< Mean contrast of the two counterfactual predictions. */
  double ipw;                 /**< Inverse propensity contrast with within-arm normalization. */
  double aipw;                /**< Augmented inverse probability weighted contrast. */
  double min_propensity;      /**< Smallest supplied or estimated treatment probability. */
  double max_propensity;      /**< Largest supplied or estimated treatment probability. */
} datamunge_causal_BinaryATE;

/** @brief Two-stage least squares point estimate and instrument relevance diagnostic.
 *  @par Example
 *  @code
 *  datamunge_causal_InstrumentalEffect estimate = {0};
 *  @endcode
 *  @see datamunge_causal_two_stage_least_squares */
typedef struct datamunge_causal_InstrumentalEffect {
  double effect;        /**< Coefficient of the endogenous exposure. */
  double first_stage_f; /**< Classical partial F statistic, infinite for zero first-stage residual norm. */
} datamunge_causal_InstrumentalEffect;

/** @brief Estimates a treatment effect using supplied nuisance predictions.
 *  @param outcome Finite observed outcomes.
 *  @param treatment Binary indicators; both arms must occur.
 *  @param propensity Treatment probabilities strictly inside (0, 1).
 *  @param control_mean Finite predicted control outcomes for all units.
 *  @param treated_mean Finite predicted treated outcomes for all units.
 *  @param out Receives the estimates and overlap extrema.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 1};
 *  const double y[] = {1, 3}, e[] = {.5, .5}, m0[] = {1, 1}, m1[] = {3, 3};
 *  datamunge_causal_BinaryATE fit;
 *  datamunge_causal_binary_ate(datamunge_cvec_f64_of(y, 2), datamunge_cvec_i32_of(a, 2),
 *      datamunge_cvec_f64_of(e, 2), datamunge_cvec_f64_of(m0, 2), datamunge_cvec_f64_of(m1, 2), &fit);
 *  @endcode
 *  @par References
 *  - doi:10.1111/j.1541-0420.2005.00377.x
 *  @see datamunge_causal_fit_binary_ate */
DATAMUNGE_C_API datamunge_status datamunge_causal_binary_ate(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_cvec_f64 propensity, datamunge_cvec_f64 control_mean, datamunge_cvec_f64 treated_mean,
    datamunge_causal_BinaryATE* out);

/** @brief Fits logistic propensities and arm-specific linear outcomes, then estimates the binary treatment effect.
 *  @param outcome Finite observed outcomes.
 *  @param treatment Binary indicators; both arms must occur.
 *  @param adjustment Finite adjustment columns, or an empty matrix for an intercept-only fit.
 *  @param out Receives the estimates and overlap extrema.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for a deficient outcome design
 *  or unstable propensity, DATAMUNGE_NO_MEMORY, DATAMUNGE_LENGTH_ERROR for an oversized design, or a solver error.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 0, 1, 1};
 *  const double y[] = {1, 2, 3, 4};
 *  datamunge_causal_BinaryATE fit;
 *  datamunge_causal_fit_binary_ate(datamunge_cvec_f64_of(y, 4), datamunge_cvec_i32_of(a, 4),
 *      (datamunge_cmat_f64){0}, &fit);
 *  @endcode
 *  @see datamunge_causal_binary_ate, datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_status datamunge_causal_fit_binary_ate(datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 adjustment, datamunge_causal_BinaryATE* out);

/** @brief Computes the treated-minus-control difference in mean changes over two periods.
 *  @param before Finite observations before treatment.
 *  @param after Finite observations after treatment in the same row order.
 *  @param treatment Binary indicators; both arms must occur.
 *  @param out Receives the difference in mean changes.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 1};
 *  const double before[] = {1, 2}, after[] = {3, 7};
 *  double effect;
 *  datamunge_causal_difference_in_differences(datamunge_cvec_f64_of(before, 2), datamunge_cvec_f64_of(after, 2),
 *      datamunge_cvec_i32_of(a, 2), &effect);
 *  @endcode
 *  @par References
 *  - doi:10.1016/j.jeconom.2020.12.001 (two-group, two-period setup).
 *  @see datamunge_causal_fit_binary_ate */
DATAMUNGE_C_API datamunge_status datamunge_causal_difference_in_differences(datamunge_cvec_f64 before,
    datamunge_cvec_f64 after, datamunge_cvec_i32 treatment, double* out);

/** @brief Fits a single endogenous exposure using two-stage least squares with an intercept.
 *  @param outcome Finite responses.
 *  @param exposure Finite endogenous covariate aligned to the responses.
 *  @param instruments Finite excluded instruments, one or more columns.
 *  @param controls Finite exogenous controls, or an empty matrix.
 *  @param out Receives the exposure coefficient and classical first-stage partial F.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for deficient rank,
 *  DATAMUNGE_LENGTH_ERROR for an oversized design, DATAMUNGE_NO_MEMORY, or a solver error.
 *  @par Example
 *  @code
 *  const double y[] = {1, 3, 3, 7}, x[] = {0, 1, 1, 3}, z[] = {0, 0, 1, 1};
 *  datamunge_causal_InstrumentalEffect fit;
 *  datamunge_causal_two_stage_least_squares(datamunge_cvec_f64_of(y, 4), datamunge_cvec_f64_of(x, 4),
 *      datamunge_cmat_f64_of(z, 4, 1), (datamunge_cmat_f64){0}, &fit);
 *  @endcode
 *  @par References
 *  - https://dash.harvard.edu/entities/publication/73120378-82c1-6bd4-e053-0100007fdf3b
 *  @see datamunge_causal_fit_binary_ate */
DATAMUNGE_C_API datamunge_status datamunge_causal_two_stage_least_squares(datamunge_cvec_f64 outcome,
    datamunge_cvec_f64 exposure, datamunge_cmat_f64 instruments, datamunge_cmat_f64 controls,
    datamunge_causal_InstrumentalEffect* out);

DATAMUNGE_C_END
#endif
