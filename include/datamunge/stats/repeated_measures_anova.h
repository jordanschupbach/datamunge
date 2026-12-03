/** @file repeated_measures_anova.h
 *  @brief Univariate repeated-measures F tests for within-subject contrast spaces, with
 *         Greenhouse-Geisser and Huynh-Feldt corrections.
 *
 *  C++: datamunge/stats/repeated_measures_anova.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_REPEATED_MEASURES_ANOVA_H
#define DATAMUNGE_STATS_REPEATED_MEASURES_ANOVA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief An F reference distribution with scaled degrees of freedom (C++ RepeatedMeasuresFTest). */
typedef struct datamunge_stats_RepeatedMeasuresFTest {
  double epsilon;        /**< Multiplier applied to both uncorrected degrees of freedom. */
  double df_numerator;   /**< Numerator degrees of freedom after scaling. */
  double df_denominator; /**< Denominator degrees of freedom after scaling. */
  double p_value;        /**< Upper tail of the F distribution. */
} datamunge_stats_RepeatedMeasuresFTest;

/** @brief Result of a repeated-measures test (C++ RepeatedMeasuresANOVAResult). */
typedef struct datamunge_stats_RepeatedMeasuresANOVAResult {
  double f_statistic;                                       /**< Common F statistic. */
  datamunge_stats_RepeatedMeasuresFTest uncorrected;        /**< Assuming sphericity. */
  datamunge_stats_RepeatedMeasuresFTest greenhouse_geisser; /**< Greenhouse-Geisser correction. */
  datamunge_stats_RepeatedMeasuresFTest huynh_feldt;        /**< Huynh-Feldt correction (if has_huynh_feldt). */
  int has_huynh_feldt; /**< Zero for a multi-contrast effect with one residual degree of freedom. */
} datamunge_stats_RepeatedMeasuresANOVAResult;

/** @brief One-way within-subject test of @p response (subjects x visits) with Helmert contrasts
 *         and a subject intercept.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("repeated-measures ANOVA: requires two subjects,
 *          two visits and finite responses", "repeated-measures ANOVA: zero residual contrast
 *          variation"); DATAMUNGE_LENGTH_ERROR ("repeated-measures ANOVA: dense workspace exceeds
 *          storage capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_repeated_measures_anova(datamunge_cmat_f64 response,
                                                                        datamunge_stats_RepeatedMeasuresANOVAResult* out);

/** @brief Tests the subject-design effect (full versus nested reduced) on the within-subject
 *         contrast space spanned by the rows of @p within_contrasts (contrasts x visits).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("repeated-measures ANOVA: incompatible shapes or
 *          nonfinite data", "... zero within-subject contrast", "... within-subject contrast must sum
 *          to zero", "... aliased within-subject contrasts", the design-basis and nesting errors);
 *          DATAMUNGE_RUNTIME_ERROR (factorization failures); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_repeated_measures_anova_designs(
    datamunge_cmat_f64 response, datamunge_cmat_f64 full_subject_design, datamunge_cmat_f64 reduced_subject_design,
    datamunge_cmat_f64 within_contrasts, datamunge_stats_RepeatedMeasuresANOVAResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_REPEATED_MEASURES_ANOVA_H */
