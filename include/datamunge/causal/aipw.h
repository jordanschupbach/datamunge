/** @file aipw.h
 *  @brief Cross-fitted augmented inverse probability weighting and targeted maximum likelihood.
 *  C++: datamunge/causal/aipw.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_AIPW_H
#define DATAMUNGE_CAUSAL_AIPW_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Synchronous treatment learner. All views are borrowed for the duration of the call.
 *  @param train_x Training covariates.
 *  @param treatment Training treatment indicators.
 *  @param test_x Covariates to predict.
 *  @param prediction Fill every slot with a finite treatment probability.
 *  @param context Caller-owned callback data.
 *  @return DATAMUNGE_OK or a failure status. */
typedef datamunge_status (*datamunge_causal_PropensityLearner)(datamunge_cmat_f64 train_x,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction, void* context);

/** @brief Synchronous arm-specific outcome learner. All views are borrowed during the call.
 *  @param train_x Training covariates in the given arm.
 *  @param outcome Observed outcomes in that arm.
 *  @param test_x Covariates to predict.
 *  @param prediction Fill every slot with a finite outcome prediction.
 *  @param context Caller-owned callback data.
 *  @return DATAMUNGE_OK or a failure status. */
typedef datamunge_status (*datamunge_causal_OutcomeLearner)(datamunge_cmat_f64 train_x,
    datamunge_cvec_f64 outcome, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction, void* context);

/** @brief Options shared by the AIPW and TMLE nuisance fits.
 *  @par Example
 *  @code
 *  datamunge_causal_NuisanceOptions nuisance = {.folds = 5, .seed = 1};
 *  @endcode
 *  @see datamunge_causal_AipwOptions */
typedef struct datamunge_causal_NuisanceOptions {
  size_t folds;                           /**< Number of stratified folds; one trains on all rows. */
  datamunge_cvec_sz fold_ids;              /**< Borrowed explicit fold ids, or empty for stratified assignment. */
  uint64_t seed;                           /**< Seed for stratified assignment, ignored when ids are supplied. */
  datamunge_causal_PropensityLearner propensity; /**< Optional treatment learner; NULL selects logistic regression. */
  void* propensity_context;                /**< Opaque context for the treatment learner. */
  datamunge_causal_OutcomeLearner outcome;  /**< Optional outcome learner; NULL selects least squares. */
  void* outcome_context;                   /**< Opaque context for the outcome learner. */
} datamunge_causal_NuisanceOptions;

/** @brief Controls for the cross-fitted AIPW estimate.
 *  @par Example
 *  @code
 *  datamunge_causal_AipwOptions options = datamunge_causal_AipwOptions_default();
 *  options.nuisance.folds = 1;
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
typedef struct datamunge_causal_AipwOptions {
  datamunge_causal_NuisanceOptions nuisance; /**< Fold assignment and learner callbacks. */
  double propensity_bound;                 /**< Clip to [bound, 1-bound], with bound in [0, .5). */
  double confidence;                       /**< Confidence level in (0, 1). */
} datamunge_causal_AipwOptions;

/** @brief Controls for targeted maximum likelihood estimation.
 *  @par Example
 *  @code
 *  datamunge_causal_TmleOptions options = datamunge_causal_TmleOptions_default();
 *  options.nuisance.folds = 1;
 *  @endcode
 *  @see datamunge_causal_targeted_mle */
typedef struct datamunge_causal_TmleOptions {
  datamunge_causal_NuisanceOptions nuisance; /**< Fold assignment and learner callbacks. */
  double propensity_bound;                 /**< Treatment probability bound in [0, .5). */
  double outcome_bound;                    /**< Initial scaled outcome probability bound in (0, .5). */
  int has_outcome_range;                   /**< Nonzero uses the supplied outcome range. */
  double outcome_min;                      /**< Lower bound of the supplied outcome range. */
  double outcome_max;                      /**< Upper bound of the supplied outcome range. */
  double confidence;                       /**< Confidence level in (0, 1). */
} datamunge_causal_TmleOptions;

/** @brief AIPW estimate with owned fitted arrays in input row order.
 *  @par Example
 *  @code
 *  datamunge_causal_AipwResult fit = {0};
 *  datamunge_causal_AipwResult_clear(&fit);
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
typedef struct datamunge_causal_AipwResult {
  size_t size;              /**< Number of rows in each returned array. */
  double ate;               /**< Estimated average treatment effect. */
  double standard_error;    /**< Influence-function standard error. */
  double lower;             /**< Lower normal confidence limit. */
  double upper;             /**< Upper normal confidence limit. */
  double p_value;           /**< Two-sided normal p-value. */
  double treated_mean;      /**< Estimated mean under treatment. */
  double control_mean;      /**< Estimated mean under control. */
  size_t clipped;           /**< Number of propensities moved to the bounds. */
  double* influence;        /**< Centered influence values. */
  double* propensity;       /**< Out-of-fold probabilities after clipping. */
  double* control_prediction; /**< Out-of-fold predictions under control. */
  double* treated_prediction; /**< Out-of-fold predictions under treatment. */
  size_t* fold_ids;          /**< Held-out fold label for each row. */
} datamunge_causal_AipwResult;

/** @brief TMLE with owned fitted arrays in input row order.
 *  @par Example
 *  @code
 *  datamunge_causal_TmleResult fit = {0};
 *  datamunge_causal_TmleResult_clear(&fit);
 *  @endcode
 *  @see datamunge_causal_targeted_mle */
typedef struct datamunge_causal_TmleResult {
  size_t size;           /**< Number of rows in each returned array. */
  double ate;            /**< Targeted ATE on the original outcome scale. */
  double standard_error; /**< Influence-function standard error. */
  double lower;          /**< Lower normal confidence limit. */
  double upper;          /**< Upper normal confidence limit. */
  double p_value;        /**< Two-sided normal p-value. */
  double treated_mean;    /**< Targeted mean under treatment. */
  double control_mean;    /**< Targeted mean under control. */
  double initial_ate;    /**< Initial plug-in estimate after bounding. */
  double epsilon[2];     /**< Fluctuation coefficients in control, treatment order. */
  size_t iterations;     /**< Number of Newton steps across both arms. */
  int converged;         /**< Nonzero when both fluctuation score equations were solved. */
  size_t clipped;        /**< Number of propensities moved to the bounds. */
  double* influence;     /**< Efficient influence values on the original outcome scale. */
  double* propensity;    /**< Out-of-fold probabilities after clipping. */
  size_t* fold_ids;       /**< Held-out fold label for each row. */
} datamunge_causal_TmleResult;

/** @brief Returns five stratified folds with seed 1, clipping at .01 and confidence .95.
 *  @return Default AIPW options.
 *  @par Example
 *  @code
 *  datamunge_causal_AipwOptions options = datamunge_causal_AipwOptions_default();
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
DATAMUNGE_C_API datamunge_causal_AipwOptions datamunge_causal_AipwOptions_default(void);

/** @brief Returns five stratified folds with seed 1, bounds .025 and .0005, and confidence .95.
 *  @return Default TMLE options with the sample outcome range.
 *  @par Example
 *  @code
 *  datamunge_causal_TmleOptions options = datamunge_causal_TmleOptions_default();
 *  @endcode
 *  @see datamunge_causal_targeted_mle */
DATAMUNGE_C_API datamunge_causal_TmleOptions datamunge_causal_TmleOptions_default(void);

/** @brief Releases and zeroes a native AIPW result.
 *  @param result Owned or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_AipwResult result = {0};
 *  datamunge_causal_AipwResult_clear(&result);
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
DATAMUNGE_C_API void datamunge_causal_AipwResult_clear(datamunge_causal_AipwResult* result);

/** @brief Releases and zeroes a native TMLE result.
 *  @param result Owned or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_TmleResult result = {0};
 *  datamunge_causal_TmleResult_clear(&result);
 *  @endcode
 *  @see datamunge_causal_targeted_mle */
DATAMUNGE_C_API void datamunge_causal_TmleResult_clear(datamunge_causal_TmleResult* result);

/** @brief Fits and predicts the default logistic propensity model.
 *  @param train_x Finite training covariates.
 *  @param treatment Binary treatment aligned to training rows.
 *  @param test_x Finite test covariates, with at least one row and predictor column.
 *  @param prediction Receives test probabilities; must have one entry per test row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for unstable fits or an empty
 *  prediction design, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a native GLM status.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 1, 0, 1, 0, 1};
 *  const double x[] = {1, 2, 3, 4, 5, 6};
 *  double prediction[6];
 *  datamunge_causal_logistic_propensity_learner(datamunge_cmat_f64_of(x, 6, 1), datamunge_cvec_i32_of(a, 6),
 *      datamunge_cmat_f64_of(x, 6, 1), datamunge_vec_f64_of(prediction, 6));
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
DATAMUNGE_C_API datamunge_status datamunge_causal_logistic_propensity_learner(datamunge_cmat_f64 train_x,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction);

/** @brief Fits and predicts the default least-squares outcome model with an intercept.
 *  @param train_x Finite training covariates.
 *  @param outcome Finite outcome aligned to training rows.
 *  @param test_x Covariates to predict, with the same width as training.
 *  @param prediction Receives one outcome prediction per test row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for deficient rank,
 *  DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a solver status.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {1, 3, 5}, test = 4;
 *  double prediction;
 *  datamunge_causal_linear_outcome_learner(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
 *      datamunge_cmat_f64_of(&test, 1, 1), datamunge_vec_f64_of(&prediction, 1));
 *  @endcode
 *  @see datamunge_causal_cross_fitted_aipw */
DATAMUNGE_C_API datamunge_status datamunge_causal_linear_outcome_learner(datamunge_cmat_f64 train_x,
    datamunge_cvec_f64 outcome, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction);

/** @brief Estimates the average treatment effect by cross-fitted augmented IPW.
 *  @param outcome Finite outcome at every row.
 *  @param treatment Binary indicators with both arms represented.
 *  @param covariates Finite design with one row per outcome.
 *  @param options Folds, bounds, confidence and learners; NULL uses defaults.
 *  @param out Receives the owned result on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR, DATAMUNGE_NO_MEMORY,
 *  DATAMUNGE_LENGTH_ERROR, or a learner or distribution error.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 0, 1, 1, 0, 1, 0, 1};
 *  const double x[] = {0, 1, 2, 3, 0, 1, 2, 3}, y[] = {0, 1, 4, 5, 0, 3, 2, 5};
 *  datamunge_causal_AipwOptions options = datamunge_causal_AipwOptions_default();
 *  options.nuisance.folds = 1;
 *  datamunge_causal_AipwResult result = {0};
 *  datamunge_causal_cross_fitted_aipw(datamunge_cvec_f64_of(y, 8), datamunge_cvec_i32_of(a, 8),
 *      datamunge_cmat_f64_of(x, 8, 1), &options, &result);
 *  datamunge_causal_AipwResult_clear(&result);
 *  @endcode
 *  @par References
 *  - V. Chernozhukov et al. (2018). Double/debiased machine learning for treatment and structural
 *    parameters. The Econometrics Journal 21(1), C1-C68. doi:10.1111/ectj.12097
 *  @see datamunge_causal_targeted_mle */
DATAMUNGE_C_API datamunge_status datamunge_causal_cross_fitted_aipw(datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
    const datamunge_causal_AipwOptions* options, datamunge_causal_AipwResult* out);

/** @brief Estimates the average treatment effect by cross-fitted logistic fluctuation.
 *  @param outcome Finite bounded outcome at every row.
 *  @param treatment Binary indicators with both arms represented.
 *  @param covariates Finite design with one row per outcome.
 *  @param options Folds, bounds, range, confidence and learners; NULL uses defaults.
 *  @param out Receives the owned result on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR, DATAMUNGE_NO_MEMORY,
 *  DATAMUNGE_LENGTH_ERROR, or a learner or distribution error.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 0, 1, 1, 0, 1, 0, 1};
 *  const double x[] = {0, 1, 2, 3, 0, 1, 2, 3}, y[] = {0, 1, 4, 5, 0, 3, 2, 5};
 *  datamunge_causal_TmleOptions options = datamunge_causal_TmleOptions_default();
 *  options.nuisance.folds = 1;
 *  datamunge_causal_TmleResult result = {0};
 *  datamunge_causal_targeted_mle(datamunge_cvec_f64_of(y, 8), datamunge_cvec_i32_of(a, 8),
 *      datamunge_cmat_f64_of(x, 8, 1), &options, &result);
 *  datamunge_causal_TmleResult_clear(&result);
 *  @endcode
 *  @par References
 *  - M. J. van der Laan and D. Rubin (2006). Targeted maximum likelihood learning. International
 *    Journal of Biostatistics 2(1). doi:10.2202/1557-4679.1043
 *  @see datamunge_causal_cross_fitted_aipw */
DATAMUNGE_C_API datamunge_status datamunge_causal_targeted_mle(datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
    const datamunge_causal_TmleOptions* options, datamunge_causal_TmleResult* out);

DATAMUNGE_C_END
#endif
