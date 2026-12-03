/** @file gage_rr.h
 *  @brief Gage repeatability and reproducibility from the two-way crossed random-effects ANOVA
 *         (AIAG MSA method).
 *
 *  C++: datamunge/stats/gage_rr.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GAGE_RR_H
#define DATAMUNGE_STATS_GAGE_RR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options (C++ defaults: tolerance NaN, multiplier 6, pool above 0.25). */
typedef struct datamunge_stats_GageOptions {
  double tolerance;              /**< USL - LSL for %tolerance (NaN: not reported). */
  double study_multiplier;       /**< Study variation = multiplier x SD. */
  double pool_interaction_above; /**< Pool the interaction when its p-value exceeds this. */
} datamunge_stats_GageOptions;

/** @brief One line of the ANOVA table. */
typedef struct datamunge_stats_GageAnovaRow {
  const char* source;    /**< Static name: "Part", "Operator", "Part x Operator" or "Repeatability". */
  double df;             /**< Degrees of freedom. */
  double sum_of_squares; /**< Sum of squares. */
  double mean_square;    /**< Mean square. */
  double f;              /**< F statistic (NaN for the error line). */
  double p_value;        /**< p-value (NaN for the error line). */
} datamunge_stats_GageAnovaRow;

/** @brief One variance component. */
typedef struct datamunge_stats_GageComponent {
  const char* source;             /**< Static component name. */
  double variance;                /**< Variance component (negative estimates set to 0). */
  double percent_contribution;    /**< 100 x variance / total variance. */
  double sd;                      /**< sqrt(variance). */
  double study_variation;         /**< multiplier x sd. */
  double percent_study_variation; /**< 100 x sd / total sd. */
  double percent_tolerance;       /**< 100 x study variation / tolerance (NaN without a tolerance). */
} datamunge_stats_GageComponent;

/** @brief Gage R&R study. */
typedef struct datamunge_stats_GageStudy {
  size_t parts;                                 /**< Number of parts. */
  size_t operators;                             /**< Number of operators. */
  size_t replicates;                            /**< Measurements per part and operator. */
  int interaction_pooled;                       /**< Nonzero when the interaction was pooled. */
  datamunge_stats_GageAnovaRow anova[4];        /**< ANOVA table (anova_count rows). */
  size_t anova_count;                           /**< 4, or 3 when pooled. */
  datamunge_stats_GageComponent components[7];  /**< Total Gage R&R, Repeatability, Reproducibility,
                                                     Operator, Operator x Part, Part-to-Part, Total Variation. */
  double distinct_categories;                   /**< floor(1.41 part SD / gage SD), at least 1 (Inf without gage variation). */
} datamunge_stats_GageStudy;

/** @brief Gage R&R from parts x operators x replicates values, ordered by part, then operator,
 *         then replicate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("gage_rr: need at least 2 parts, 2 operators
 *          and 2 replicates", "gage_rr: need parts x operators x replicates finite values", "gage_rr:
 *          multiplier and tolerance must be positive", "gage_rr: the measurements do not vary"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gage_rr(const double* values, size_t n, size_t parts,
                                                        size_t operators, size_t replicates,
                                                        const datamunge_stats_GageOptions* options,
                                                        datamunge_stats_GageStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GAGE_RR_H */
