/** @file heterogeneity.h
 *  @brief Subgroup effects and linear projections of doubly robust pseudo-outcomes.
 *
 *  C++: datamunge/causal/heterogeneity.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_HETEROGENEITY_H
#define DATAMUNGE_CAUSAL_HETEROGENEITY_H

#include <datamunge/base/text.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief One subgroup average treatment effect and its normal interval. */
typedef struct datamunge_causal_SubgroupEffect {
  datamunge_text group;  /**< Label, owned by the result of datamunge_causal_subgroup_effects(). */
  size_t size;            /**< Number of units. */
  double estimate;        /**< Mean pseudo-outcome. */
  double standard_error;  /**< Sample standard deviation divided by the square root of the subgroup size. */
  double lower;           /**< Lower confidence limit. */
  double upper;           /**< Upper confidence limit. */
} datamunge_causal_SubgroupEffect;

/** @brief Owned linear projection estimates and pointwise intervals. */
typedef struct datamunge_causal_LinearCate {
  size_t n_coefficients;    /**< Number of coefficients, including the intercept. */
  size_t n_cases;           /**< Number of fitted units. */
  double* coefficients;    /**< Intercept then one slope per covariate. */
  double* standard_errors; /**< HC1 standard errors. */
  double* cate;             /**< Predicted CATE in input order. */
  double* cate_lower;       /**< Lower pointwise limits. */
  double* cate_upper;       /**< Upper pointwise limits. */
} datamunge_causal_LinearCate;

/** @brief Reconstructs each AIPW pseudo-outcome as the ATE plus its centered influence value.
 *  @param ate The estimated ATE.
 *  @param influence Centered influence values in unit order.
 *  @param out Preallocated output of the same size. Exact in-place replacement is allowed.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched views.
 *  @see datamunge_causal_subgroup_effects(), datamunge_causal_best_linear_projection()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_aipw_pseudo_outcomes(double ate,
    datamunge_cvec_f64 influence, datamunge_vec_f64 out);

/** @brief Averages pseudo-outcomes by subgroup, with normal intervals, in order of first appearance.
 *  @param pseudo_outcome Pseudo-outcomes in unit order.
 *  @param group One label per unit, compared by byte contents and length.
 *  @param n_group Number of labels.
 *  @param confidence Confidence level in (0,1).
 *  @param out Receives the owned subgroup array on success.
 *  @param n_out Receives the number of subgroups. Free the result with datamunge_causal_SubgroupEffect_array_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched views, invalid confidence
 *          or fewer than two units per group, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double y[] = {1, 3, 5, 7};
 *  const datamunge_text keys[] = {{"a", 1}, {"a", 1}, {"b", 1}, {"b", 1}};
 *  datamunge_causal_SubgroupEffect* groups = NULL;
 *  size_t count = 0;
 *  if (datamunge_causal_subgroup_effects(datamunge_cvec_f64_of(y, 4), keys, 4, .95,
 *                                         &groups, &count) == DATAMUNGE_OK)
 *    datamunge_causal_SubgroupEffect_array_free(groups, count);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_subgroup_effects(datamunge_cvec_f64 pseudo_outcome,
    const datamunge_text* group, size_t n_group, double confidence,
    datamunge_causal_SubgroupEffect** out, size_t* n_out);

/** @brief Frees labels and their containing array returned by datamunge_causal_subgroup_effects().
 *  @param groups The returned array, or NULL.
 *  @param n_groups The number of returned groups. */
DATAMUNGE_C_API void datamunge_causal_SubgroupEffect_array_free(datamunge_causal_SubgroupEffect* groups, size_t n_groups);

/** @brief Fits a least-squares projection with intercept, HC1 covariance and pointwise normal intervals.
 *  @param pseudo_outcome Pseudo-outcomes in unit order.
 *  @param covariates Unit-by-modifier design, excluding the intercept.
 *  @param confidence Confidence level in (0,1).
 *  @param out Receives the results on success. Release them with datamunge_causal_LinearCate_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions or confidence,
 *          DATAMUNGE_RUNTIME_ERROR for collinearity, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double y[] = {1, 3, 5, 7}, x[] = {0, 1, 2, 3};
 *  datamunge_causal_LinearCate result = {0};
 *  if (datamunge_causal_best_linear_projection(datamunge_cvec_f64_of(y, 4),
 *      datamunge_cmat_f64_of(x, 4, 1), .95, &result) == DATAMUNGE_OK)
 *    datamunge_causal_LinearCate_free(&result);
 *  @endcode
 *  @par References
 *  - V. Semenova and V. Chernozhukov (2021). Debiased machine learning of conditional average
 *    treatment effects and other causal functions. doi:10.1093/ectj/utaa027
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_best_linear_projection(datamunge_cvec_f64 pseudo_outcome,
    datamunge_cmat_f64 covariates, double confidence, datamunge_causal_LinearCate* out);

/** @brief Releases a projection result and resets its fields.
 *  @param result The returned result or NULL. */
DATAMUNGE_C_API void datamunge_causal_LinearCate_free(datamunge_causal_LinearCate* result);

DATAMUNGE_C_END
#endif
