/** @file staggered_did.h
 *  @brief Callaway-Sant'Anna difference-in-differences with staggered adoption: group-time average
 *         treatment effects (unconditional parallel trends) with influence-function standard errors,
 *         and the event-study, cohort and simple aggregations of R's did package.
 *
 *  C++: datamunge/causal/staggered_did.hpp wraps this API (datamunge::causal::staggered_did).
 *
 *  Reference: B. Callaway and P. H. C. Sant'Anna (2021), Difference-in-differences with multiple
 *  time periods, J. Econometrics 225, 200-230.
 */
#ifndef DATAMUNGE_CAUSAL_STAGGERED_DID_H
#define DATAMUNGE_CAUSAL_STAGGERED_DID_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Comparison units. */
typedef enum datamunge_causal_DidControlGroup {
  DATAMUNGE_CAUSAL_DID_NEVER_TREATED = 0,  /**< Units never treated during the panel. */
  DATAMUNGE_CAUSAL_DID_NOT_YET_TREATED = 1 /**< Never-treated plus units first treated after both periods. */
} datamunge_causal_DidControlGroup;

/** @brief Base-period convention. */
typedef enum datamunge_causal_DidBasePeriod {
  DATAMUNGE_CAUSAL_DID_BASE_VARYING = 0,  /**< Pre-period effects compare consecutive periods. */
  DATAMUNGE_CAUSAL_DID_BASE_UNIVERSAL = 1 /**< Every effect uses g - 1 - anticipation as the base. */
} datamunge_causal_DidBasePeriod;

/** @brief Options of datamunge_causal_staggered_did(). */
typedef struct datamunge_causal_StaggeredDidOptions {
  datamunge_causal_DidControlGroup control_group; /**< Comparison units. */
  datamunge_causal_DidBasePeriod base_period;     /**< Base-period convention. */
  size_t anticipation;                            /**< Periods before adoption with possible effects. */
  double confidence;                              /**< Level of the pointwise normal intervals. */
} datamunge_causal_StaggeredDidOptions;

/** @brief Defaults: never-treated controls, varying base, no anticipation, 95% intervals.
 *  @return The options. */
DATAMUNGE_C_INLINE datamunge_causal_StaggeredDidOptions datamunge_causal_StaggeredDidOptions_default(void) {
  datamunge_causal_StaggeredDidOptions o = {DATAMUNGE_CAUSAL_DID_NEVER_TREATED, DATAMUNGE_CAUSAL_DID_BASE_VARYING, 0,
                                            0.95};
  return o;
}

/** @brief ATT(g, t) of one cohort in one period. */
typedef struct datamunge_causal_GroupTimeEffect {
  double group;          /**< First treated period of the cohort. */
  double time;           /**< Period of the effect. */
  double base;           /**< Base period compared against. */
  double att;            /**< Effect estimate (0 at the universal base period). */
  double standard_error; /**< Influence-function standard error (NaN at the universal base period). */
  double lower;          /**< Lower pointwise confidence limit. */
  double upper;          /**< Upper pointwise confidence limit. */
  size_t treated;        /**< Units in the cohort. */
  size_t controls;       /**< Comparison units. */
} datamunge_causal_GroupTimeEffect;

/** @brief A weighted aggregate of group-time effects. */
typedef struct datamunge_causal_AggregatedEffect {
  double key;            /**< Event time, cohort, or 0 for an overall summary. */
  double att;            /**< Weighted average of group-time effects. */
  double standard_error; /**< Standard error including the estimation of the cohort weights. */
  double lower;          /**< Lower pointwise confidence limit. */
  double upper;          /**< Upper pointwise confidence limit. */
} datamunge_causal_AggregatedEffect;

/** @brief Results of datamunge_causal_staggered_did(); release with datamunge_causal_StaggeredDid_free(). */
typedef struct datamunge_causal_StaggeredDid {
  datamunge_causal_GroupTimeEffect* group_time;   /**< ATT(g, t) for every cohort and estimable period. */
  size_t group_time_count;                        /**< Number of group-time effects. */
  datamunge_causal_AggregatedEffect* event_study; /**< Dynamic effects by event time t - g. */
  size_t event_study_count;                       /**< Number of event times. */
  datamunge_causal_AggregatedEffect dynamic_overall; /**< Average of event-study effects over e >= 0 (zero when none). */
  datamunge_causal_AggregatedEffect* by_group;    /**< Average post-treatment effect of each cohort. */
  size_t by_group_count;                          /**< Number of cohorts with post-treatment effects. */
  datamunge_causal_AggregatedEffect group_overall; /**< Cohort averages weighted by cohort size (zero when none). */
  datamunge_causal_AggregatedEffect simple;       /**< Post-treatment ATT(g, t) weighted by cohort size (zero when none). */
  size_t units;                                   /**< Units in the balanced panel after dropping always-treated. */
} datamunge_causal_StaggeredDid;

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_causal_StaggeredDid_free(datamunge_causal_StaggeredDid* result);

/** @brief Callaway-Sant'Anna group-time effects and aggregations from a balanced long panel.
 *  @param unit Unit identifiers.
 *  @param period Periods.
 *  @param cohort First treated period of the row's unit (0, or a value after the last period, for never treated).
 *  @param outcome Outcomes.
 *  @param rows Number of rows of each column.
 *  @param options Options (NULL for the defaults).
 *  @param[out] out The result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("staggered_did: unit, period, cohort and outcome must
 *          have equal length" for no rows, "staggered_did: confidence must lie in (0, 1)", "staggered_did:
 *          values must be finite and cohorts nonnegative", "staggered_did: the panel must be balanced
 *          (every unit in every period once)", "staggered_did: duplicate unit-period observation",
 *          "staggered_did: cohort must be constant within a unit", "staggered_did: no cohort is treated
 *          within the panel", "staggered_did: no comparison units for a group-time effect");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_staggered_did(const double* unit, const double* period,
                                                                const double* cohort, const double* outcome,
                                                                size_t rows,
                                                                const datamunge_causal_StaggeredDidOptions* options,
                                                                datamunge_causal_StaggeredDid* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_STAGGERED_DID_H */
