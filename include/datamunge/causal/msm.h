/** @file msm.h
 *  @brief Longitudinal inverse probability weights and marginal structural models.
 *  C++: datamunge/causal/msm.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_MSM_H
#define DATAMUNGE_CAUSAL_MSM_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Event indicators and the two pooled logistic designs, borrowed for the call.
 *  @par Example
 *  @code
 *  const int32_t event[] = {0, 1};
 *  datamunge_causal_LongitudinalWeightModel model = {.event = datamunge_cvec_i32_of(event, 2)};
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
typedef struct datamunge_causal_LongitudinalWeightModel {
  datamunge_cvec_i32 event;       /**< Binary event at each row. */
  datamunge_cmat_f64 numerator;   /**< Optional numerator columns, excluding intercept. */
  datamunge_cmat_f64 denominator; /**< Denominator columns, excluding intercept, with one row per interval. */
} datamunge_causal_LongitudinalWeightModel;

/** @brief Rows included when estimating a person's weights.
 *  @par Example
 *  @code
 *  datamunge_causal_WeightRiskSet risk = DATAMUNGE_CAUSAL_WEIGHT_UNTIL_EVENT;
 *  @endcode
 *  @see datamunge_causal_LongitudinalWeightOptions */
typedef enum datamunge_causal_WeightRiskSet {
  DATAMUNGE_CAUSAL_WEIGHT_ALL_ROWS,    /**< Every interval, including intervals after an event. */
  DATAMUNGE_CAUSAL_WEIGHT_UNTIL_EVENT  /**< Rows up to and including the first event per person. */
} datamunge_causal_WeightRiskSet;

/** @brief Controls for longitudinal weights.
 *  @par Example
 *  @code
 *  datamunge_causal_LongitudinalWeightOptions options = datamunge_causal_LongitudinalWeightOptions_default();
 *  options.truncation = .01;
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
typedef struct datamunge_causal_LongitudinalWeightOptions {
  datamunge_causal_WeightRiskSet risk_set; /**< Modeled rows. */
  int stabilized;                         /**< Nonzero fits the numerator model. */
  double truncation;                      /**< Type-7 tail probability for truncation in [0, .5). */
} datamunge_causal_LongitudinalWeightOptions;

/** @brief Owned weights, risk-set indicators and fitted values.
 *  @par Example
 *  @code
 *  datamunge_causal_LongitudinalWeights weights = {0};
 *  datamunge_causal_LongitudinalWeights_clear(&weights);
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
typedef struct datamunge_causal_LongitudinalWeights {
  size_t size;                      /**< Number of person-time rows. */
  double* weights;                  /**< Cumulative weights in input row order. */
  double* truncated;                /**< Weights after optional truncation. */
  double* numerator_probability;    /**< Numerator probabilities, one when unstabilized and NaN outside the risk set. */
  double* denominator_probability;  /**< Denominator probabilities, NaN outside the risk set. */
  uint8_t* at_risk;                  /**< One on included rows and zero otherwise. */
  size_t numerator_count;           /**< Number of numerator coefficients, zero when unstabilized. */
  double* numerator_coefficients;   /**< Intercept and slopes, NULL when unstabilized. */
  size_t denominator_count;         /**< Number of denominator coefficients. */
  double* denominator_coefficients; /**< Intercept and slopes. */
  double mean;                      /**< Mean of the untruncated weights. */
  double min;                       /**< Minimum untruncated weight. */
  double max;                       /**< Maximum untruncated weight. */
} datamunge_causal_LongitudinalWeights;

/** @brief Returns stabilized weights through the first event, without truncation.
 *  @return Default controls.
 *  @par Example
 *  @code
 *  datamunge_causal_LongitudinalWeightOptions options = datamunge_causal_LongitudinalWeightOptions_default();
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
DATAMUNGE_C_API datamunge_causal_LongitudinalWeightOptions datamunge_causal_LongitudinalWeightOptions_default(void);

/** @brief Releases the owned output arrays and resets the weight result.
 *  @param result Zero-initialized or owned result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_LongitudinalWeights result = {0};
 *  datamunge_causal_LongitudinalWeights_clear(&result);
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
DATAMUNGE_C_API void datamunge_causal_LongitudinalWeights_clear(datamunge_causal_LongitudinalWeights* result);

/** @brief Computes cumulative stabilized or unstabilized inverse probability weights.
 *  @param id Individual ids, contiguous and time-ordered within each person.
 *  @param model Binary events and finite covariates for the pooled logistics.
 *  @param options Risk-set and truncation controls, or NULL for defaults.
 *  @param out Receives an owned result on success. Clear any prior result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for unstable logistic fits,
 *  DATAMUNGE_LENGTH_ERROR for oversized designs, DATAMUNGE_NO_MEMORY, or a solver status.
 *  @par Example
 *  @code
 *  const size_t id[] = {1, 1, 1, 2, 2, 2, 2};
 *  const int32_t a[] = {0, 0, 1, 0, 0, 1, 0};
 *  const double x[] = {0, 1, 0, 1, 0, 1, 0};
 *  const datamunge_causal_LongitudinalWeightModel model = {datamunge_cvec_i32_of(a, 7),
 *      (datamunge_cmat_f64){0}, datamunge_cmat_f64_of(x, 7, 1)};
 *  datamunge_causal_LongitudinalWeights result = {0};
 *  datamunge_causal_longitudinal_weights(datamunge_cvec_sz_of(id, 7), model, NULL, &result);
 *  datamunge_causal_LongitudinalWeights_clear(&result);
 *  @endcode
 *  @par References
 *  - J. M. Robins, M. A. Hernan and B. Brumback (2000). Marginal structural models and causal
 *    inference in epidemiology. Epidemiology 11(5), 550-560. doi:10.1097/00001648-200009000-00011
 *  - S. R. Cole and M. A. Hernan (2008). Constructing inverse probability weights for marginal
 *    structural models. American Journal of Epidemiology 168(6), 656-664. doi:10.1093/aje/kwn164
 *  @see datamunge_causal_fit_marginal_structural_model */
DATAMUNGE_C_API datamunge_status datamunge_causal_longitudinal_weights(datamunge_cvec_sz id,
    datamunge_causal_LongitudinalWeightModel model, const datamunge_causal_LongitudinalWeightOptions* options,
    datamunge_causal_LongitudinalWeights* out);

/** @brief Outcome model family.
 *  @par Example
 *  @code
 *  datamunge_causal_MsmFamily family = DATAMUNGE_CAUSAL_MSM_LINEAR;
 *  @endcode
 *  @see datamunge_causal_fit_marginal_structural_model */
typedef enum datamunge_causal_MsmFamily {
  DATAMUNGE_CAUSAL_MSM_LOGISTIC, /**< Binary response with pooled logistic link. */
  DATAMUNGE_CAUSAL_MSM_LINEAR    /**< Continuous response with identity link. */
} datamunge_causal_MsmFamily;

/** @brief Owned coefficients and individual-clustered sandwich inference.
 *  @par Example
 *  @code
 *  datamunge_causal_MsmFit fit = {0};
 *  datamunge_causal_MsmFit_clear(&fit);
 *  @endcode
 *  @see datamunge_causal_fit_marginal_structural_model */
typedef struct datamunge_causal_MsmFit {
  size_t size;             /**< Number of coefficients including intercept. */
  double* coefficients;    /**< Intercept followed by the coefficients of the design columns. */
  double* standard_errors; /**< Cluster-robust standard errors. */
  double* covariance;      /**< Cluster-robust covariance matrix, row-major. */
  double* z_values;        /**< Coefficients divided by standard errors. */
  double* p_values;        /**< Two-sided normal p-values. */
  double* lower;           /**< Lower confidence limits. */
  double* upper;           /**< Upper confidence limits. */
  size_t clusters;         /**< Number of distinct individual ids, including zero-weight rows. */
  size_t iterations;       /**< Number of estimating equation updates. */
  int converged;           /**< Whether a finite iterate met the stopping rule. */
} datamunge_causal_MsmFit;

/** @brief Releases the owned outcome-model result and resets it.
 *  @param fit Zero-initialized or owned fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_MsmFit fit = {0};
 *  datamunge_causal_MsmFit_clear(&fit);
 *  @endcode
 *  @see datamunge_causal_fit_marginal_structural_model */
DATAMUNGE_C_API void datamunge_causal_MsmFit_clear(datamunge_causal_MsmFit* fit);

/** @brief Fits a weighted marginal structural model with individual-clustered covariance.
 *  @param outcome Finite outcomes, binary for logistic models.
 *  @param design Finite covariates, excluding intercept.
 *  @param weights Finite nonnegative row weights.
 *  @param id Individual ids, in any row order.
 *  @param family Logistic or linear.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives an owned fit on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for deficient rank,
 *  DATAMUNGE_LENGTH_ERROR for oversized designs, DATAMUNGE_NO_MEMORY or a solver/distribution status.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 3, 3, 4, 5}, a[] = {0, 0, 0, 1, 1, 1}, w = 1;
 *  const size_t id[] = {1, 2, 3, 4, 5, 6};
 *  datamunge_causal_MsmFit fit = {0};
 *  datamunge_causal_fit_marginal_structural_model(datamunge_cvec_f64_of(y, 6), datamunge_cmat_f64_of(a, 6, 1),
 *      (datamunge_cvec_f64){&w, 6, 0}, datamunge_cvec_sz_of(id, 6), DATAMUNGE_CAUSAL_MSM_LINEAR, .95, &fit);
 *  datamunge_causal_MsmFit_clear(&fit);
 *  @endcode
 *  @see datamunge_causal_longitudinal_weights */
DATAMUNGE_C_API datamunge_status datamunge_causal_fit_marginal_structural_model(datamunge_cvec_f64 outcome,
    datamunge_cmat_f64 design, datamunge_cvec_f64 weights, datamunge_cvec_sz id, datamunge_causal_MsmFamily family,
    double confidence, datamunge_causal_MsmFit* out);

DATAMUNGE_C_END
#endif
