/** @file matching.h
 *  @brief Logistic propensity scores and nearest-neighbor matching.
 *  C++: datamunge/causal/matching.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_MATCHING_H
#define DATAMUNGE_CAUSAL_MATCHING_H

#include <datamunge/causal/balance.h>

DATAMUNGE_C_BEGIN

/** @brief Treated-unit matching order.
 *  @par Example
 *  @code
 *  datamunge_causal_MatchOrder order = DATAMUNGE_CAUSAL_MATCH_DATA;
 *  @endcode
 *  @see datamunge_causal_match_on_propensity */
typedef enum datamunge_causal_MatchOrder {
  DATAMUNGE_CAUSAL_MATCH_LARGEST,  /**< Descending score, the default. */
  DATAMUNGE_CAUSAL_MATCH_SMALLEST, /**< Ascending score. */
  DATAMUNGE_CAUSAL_MATCH_DATA      /**< Original input order. */
} datamunge_causal_MatchOrder;

/** @brief Greedy matching controls.
 *  @par Example
 *  @code
 *  datamunge_causal_PropensityMatchOptions options = datamunge_causal_PropensityMatchOptions_default();
 *  options.ratio = 2;
 *  @endcode
 *  @see datamunge_causal_match_on_propensity */
typedef struct datamunge_causal_PropensityMatchOptions {
  size_t ratio;                     /**< Positive maximum controls per treated unit. */
  int replace;                      /**< Nonzero allows control reuse across treated units. */
  int has_caliper;                  /**< Nonzero activates the supplied caliper. */
  double caliper;                    /**< Positive width in whole-sample score standard deviations. */
  int logit_distance;               /**< Nonzero measures distance in log-odds units. */
  datamunge_causal_MatchOrder order; /**< Order of treated units. */
} datamunge_causal_PropensityMatchOptions;

/** @brief Owned matching output. Offsets encode the controls of each treated row in matching order.
 *  @par Example
 *  @code
 *  datamunge_causal_PropensityMatch match = {0};
 *  datamunge_causal_PropensityMatch_clear(&match);
 *  @endcode
 *  @see datamunge_causal_matched_effect */
typedef struct datamunge_causal_PropensityMatch {
  size_t size;                             /**< Number of units. */
  double* propensity;                       /**< Fitted or supplied score for each unit. */
  size_t* offsets;                          /**< size + 1 indices into controls. */
  size_t* controls;                         /**< Matched control indices, ordered within each row's slice. */
  double* weights;                          /**< ATT weights, zero for unmatched rows. */
  size_t* subclass;                         /**< Treated index of each matched set, or SIZE_MAX. */
  size_t matched_treated;                   /**< Count of treated units with a match. */
  size_t matched_controls;                  /**< Count of distinct matched controls. */
  double caliper_width;                     /**< Caliper on the chosen distance scale, or infinity. */
  datamunge_causal_CovariateBalance before; /**< Unmatched covariate diagnostics. */
  datamunge_causal_CovariateBalance after;  /**< Matched, weighted covariate diagnostics. */
} datamunge_causal_PropensityMatch;

/** @brief Returns the default 1:1 matching controls, without replacement or a caliper.
 *  @return Default controls.
 *  @par Example
 *  @code
 *  datamunge_causal_PropensityMatchOptions options = datamunge_causal_PropensityMatchOptions_default();
 *  @endcode
 *  @see datamunge_causal_match_on_propensity */
DATAMUNGE_C_API datamunge_causal_PropensityMatchOptions datamunge_causal_PropensityMatchOptions_default(void);

/** @brief Releases a matching result and resets all fields.
 *  @param match Zero-initialized or owned result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_causal_PropensityMatch match = {0};
 *  datamunge_causal_PropensityMatch_clear(&match);
 *  @endcode
 *  @see datamunge_causal_match_on_propensity */
DATAMUNGE_C_API void datamunge_causal_PropensityMatch_clear(datamunge_causal_PropensityMatch* match);

/** @brief Fits a binomial logit model of treatment on an intercept and the covariates.
 *  @param treatment Binary treatment indicators with both arms present.
 *  @param covariates Finite design columns, one row per unit unless there are zero columns.
 *  @param out Caller-owned fitted probability view, one slot per unit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for unstable fits,
 *  DATAMUNGE_NO_MEMORY, DATAMUNGE_LENGTH_ERROR, or a status from the GLM.
 *  @par Example
 *  @code
 *  const int32_t a[] = {0, 1, 0, 1};
 *  double p[4];
 *  datamunge_causal_propensity_scores(datamunge_cvec_i32_of(a, 4), (datamunge_cmat_f64){0}, datamunge_vec_f64_of(p, 4));
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_status datamunge_causal_propensity_scores(datamunge_cvec_i32 treatment,
    datamunge_cmat_f64 covariates, datamunge_vec_f64 out);

/** @brief Matches treated units to their nearest admissible controls.
 *
 *  Without replacement matching runs in rounds. At equal distance, scores on or above
 *  the treated score prefer the earlier row, and scores below it prefer the later row.
 *  @param treatment Binary treatment indicators with both arms present.
 *  @param propensity Probabilities strictly inside (0, 1).
 *  @param covariates Finite columns for balance diagnostics, or zero columns.
 *  @param options Matching controls, or NULL for defaults.
 *  @param out Receives an owned result on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code
 *  const int32_t a[] = {1, 0, 1, 0};
 *  const double p[] = {.3, .31, .7, .71};
 *  datamunge_causal_PropensityMatch match = {0};
 *  datamunge_causal_match_on_propensity(datamunge_cvec_i32_of(a, 4), datamunge_cvec_f64_of(p, 4),
 *      (datamunge_cmat_f64){0}, NULL, &match);
 *  datamunge_causal_PropensityMatch_clear(&match);
 *  @endcode
 *  @par References
 *  - D. E. Ho, K. Imai, G. King and E. A. Stuart (2011). MatchIt: Nonparametric preprocessing
 *    for parametric causal inference. Journal of Statistical Software 42(8). doi:10.18637/jss.v042.i08
 *  @see datamunge_causal_propensity_score_match */
DATAMUNGE_C_API datamunge_status datamunge_causal_match_on_propensity(datamunge_cvec_i32 treatment,
    datamunge_cvec_f64 propensity, datamunge_cmat_f64 covariates,
    const datamunge_causal_PropensityMatchOptions* options, datamunge_causal_PropensityMatch* out);

/** @brief Fits logistic propensity scores and matches on them.
 *  @param treatment Binary treatment indicators with both arms present.
 *  @param covariates Finite design columns, or zero columns.
 *  @param options Matching controls, or NULL for defaults.
 *  @param out Receives an owned result on success. Clear any previous result before calling.
 *  @return A status from propensity fitting or matching.
 *  @par Example
 *  @code
 *  const int32_t a[] = {1, 0, 1, 0};
 *  datamunge_causal_PropensityMatch match = {0};
 *  datamunge_causal_propensity_score_match(datamunge_cvec_i32_of(a, 4), (datamunge_cmat_f64){0}, NULL, &match);
 *  datamunge_causal_PropensityMatch_clear(&match);
 *  @endcode
 *  @see datamunge_causal_match_on_propensity */
DATAMUNGE_C_API datamunge_status datamunge_causal_propensity_score_match(datamunge_cvec_i32 treatment,
    datamunge_cmat_f64 covariates, const datamunge_causal_PropensityMatchOptions* options,
    datamunge_causal_PropensityMatch* out);

/** @brief Computes an HC1 matched effect, clustering by matched set when available.
 *  @param outcome Outcomes finite on positive-weight units.
 *  @param treatment Binary arm labels on positive-weight units.
 *  @param weights Matching weights, including zero for excluded units.
 *  @param subclass Matched-set ids or SIZE_MAX for unclustered units, one entry per unit.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives the estimate and t inference.
 *  @return A status from validation or weighted contrast inference.
 *  @par Example
 *  @code
 *  const int32_t a[] = {1, 0, 1, 0};
 *  const double p[] = {.3, .31, .7, .71}, y[] = {4, 1, 6, 2};
 *  datamunge_causal_PropensityMatch match = {0};
 *  datamunge_causal_MatchedEffect effect;
 *  datamunge_causal_match_on_propensity(datamunge_cvec_i32_of(a, 4), datamunge_cvec_f64_of(p, 4),
 *      (datamunge_cmat_f64){0}, NULL, &match);
 *  datamunge_causal_matched_effect(datamunge_cvec_f64_of(y, 4), datamunge_cvec_i32_of(a, 4),
 *      datamunge_cvec_f64_of(match.weights, 4), datamunge_cvec_sz_of(match.subclass, 4), .95, &effect);
 *  datamunge_causal_PropensityMatch_clear(&match);
 *  @endcode
 *  @see datamunge_causal_weighted_contrast */
DATAMUNGE_C_API datamunge_status datamunge_causal_matched_effect(datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, datamunge_cvec_f64 weights, datamunge_cvec_sz subclass, double confidence,
    datamunge_causal_MatchedEffect* out);

DATAMUNGE_C_END

#endif
