/** @file anova_measures.h
 *  @brief ANOVA effect-size ratios (eta, partial eta, omega, partial omega squared) and the
 *         Shrout-Fleiss / McGraw-Wong intraclass correlations, in long double internally.
 *
 *  C++: datamunge/stats/anova_measures.hpp (anova_effect_sizes, intraclass_correlation) wraps
 *  this API.
 */
#ifndef DATAMUNGE_STATS_ANOVA_MEASURES_H
#define DATAMUNGE_STATS_ANOVA_MEASURES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Variance-explained ratios of one ANOVA term (C++ AnovaEffectSizes). */
typedef struct datamunge_stats_AnovaEffectSizes {
  double eta_squared;           /**< Term SS / total SS. */
  double partial_eta_squared;   /**< Term SS / (term + residual SS). */
  double omega_squared;         /**< Bias-corrected term share of the total. */
  double partial_omega_squared; /**< Bias-corrected term share of term plus residual. */
} datamunge_stats_AnovaEffectSizes;

/** @brief ICC ANOVA model (C++ IccModel, same values). */
typedef enum datamunge_stats_IccModel {
  DATAMUNGE_STATS_ICC_ONE_WAY_RANDOM = 0, /**< Each target may have a different panel. */
  DATAMUNGE_STATS_ICC_TWO_WAY_RANDOM = 1, /**< One random panel rates every target. */
  DATAMUNGE_STATS_ICC_TWO_WAY_MIXED  = 2  /**< One fixed panel rates every target. */
} datamunge_stats_IccModel;

/** @brief ICC agreement definition (C++ IccDefinition, same values). */
typedef enum datamunge_stats_IccDefinition {
  DATAMUNGE_STATS_ICC_ABSOLUTE_AGREEMENT = 0, /**< Rater offsets count as disagreement. */
  DATAMUNGE_STATS_ICC_CONSISTENCY        = 1  /**< Rater offsets are removed. */
} datamunge_stats_IccDefinition;

/** @brief ICC rating unit (C++ IccUnit, same values). */
typedef enum datamunge_stats_IccUnit {
  DATAMUNGE_STATS_ICC_SINGLE  = 0, /**< One rating. */
  DATAMUNGE_STATS_ICC_AVERAGE = 1  /**< The mean of the panel's ratings. */
} datamunge_stats_IccUnit;

/** @brief An intraclass correlation and its selection (C++ IntraclassCorrelation). */
typedef struct datamunge_stats_IntraclassCorrelation {
  double                        estimate;   /**< Untruncated ANOVA estimate. */
  datamunge_stats_IccModel      model;      /**< Model. */
  datamunge_stats_IccDefinition definition; /**< Definition. */
  datamunge_stats_IccUnit       unit;       /**< Unit. */
  size_t                        targets;    /**< Rows of the table. */
  size_t                        raters;     /**< Columns of the table. */
} datamunge_stats_IntraclassCorrelation;

/** @brief Effect sizes of one term from its sums of squares and degrees of freedom.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ANOVA effect sizes: invalid sum of squares or
 *          degrees of freedom") or DATAMUNGE_OVERFLOW ("ANOVA measure: estimate exceeds finite
 *          double range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_anova_effect_sizes(double term_ss, double residual_ss, double total_ss,
                                                                    double term_df, double residual_df,
                                                                    datamunge_stats_AnovaEffectSizes* out);

/** @brief ICC of a targets x raters table of finite ratings (at least 2 x 2).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ICC: invalid model, definition, unit or
 *          dimensions", "ICC: ratings must be finite", "ICC: no variation for the selected
 *          definition", "ICC: zero coefficient denominator"); or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_intraclass_correlation(datamunge_cmat_f64 ratings,
                                                                        datamunge_stats_IccModel model,
                                                                        datamunge_stats_IccDefinition definition,
                                                                        datamunge_stats_IccUnit unit,
                                                                        datamunge_stats_IntraclassCorrelation* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ANOVA_MEASURES_H */
