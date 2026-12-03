/** @file standardized_effects.h
 *  @brief Standardized mean differences (Cohen's d, Hedges' g) for one-sample, paired and pooled
 *         two-sample designs, with exact noncentral-t confidence intervals.
 *
 *  C++: datamunge/stats/standardized_effects.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_STANDARDIZED_EFFECTS_H
#define DATAMUNGE_STATS_STANDARDIZED_EFFECTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Standard deviation convention. */
typedef enum datamunge_stats_MeanDifferenceStandardization {
  DATAMUNGE_STATS_STANDARDIZATION_SAMPLE_SD = 0,             /**< SD of one sample. */
  DATAMUNGE_STATS_STANDARDIZATION_PAIRED_DIFFERENCE_SD = 1,  /**< SD of within-pair differences. */
  DATAMUNGE_STATS_STANDARDIZATION_POOLED_SD = 2              /**< Pooled SD of two independent groups. */
} datamunge_stats_MeanDifferenceStandardization;

/** @brief Effect estimate and interval (C++ StandardizedMeanDifference). */
typedef struct datamunge_stats_StandardizedMeanDifference {
  double cohen_d;     /**< Mean contrast divided by the sample standardizer. */
  int has_hedges_g;   /**< Zero at one residual degree of freedom. */
  double hedges_g;    /**< Bias-adjusted estimate (valid when has_hedges_g). */
  double lower;       /**< Lower confidence limit for the population effect. */
  double upper;       /**< Upper confidence limit. */
  datamunge_stats_MeanDifferenceStandardization standardization; /**< SD convention. */
  double standardizer;       /**< Observed SD in original units (inf beyond double range). */
  size_t degrees_of_freedom; /**< Residual degrees of freedom. */
} datamunge_stats_StandardizedMeanDifference;

/** @brief One-sample effect (mean - reference_mean) / sd.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, OVERFLOW or a noncentral-t error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_sample_standardized_mean_difference(
    const double* sample, size_t n, double reference_mean, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out);
/** @brief Paired effect: mean difference over the SD of differences.  @return As above. */
DATAMUNGE_C_API datamunge_status datamunge_stats_paired_standardized_mean_difference(
    const double* first, size_t first_size, const double* second, size_t second_size, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out);
/** @brief Two-sample effect over the pooled SD.  @return As above. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pooled_standardized_mean_difference(
    const double* first, size_t first_size, const double* second, size_t second_size, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_STANDARDIZED_EFFECTS_H */
