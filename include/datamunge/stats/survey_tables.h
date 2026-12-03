/** @file survey_tables.h
 *  @brief Design-based tests of independence in two-way tables (svychisq): Rao-Scott first- and
 *         second-order corrections and (adjusted) Wald tests.
 *
 *  C++: datamunge/stats/survey_tables.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVEY_TABLES_H
#define DATAMUNGE_STATS_SURVEY_TABLES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/survey.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One corrected test (C++ SurveyTableTest). */
typedef struct datamunge_stats_SurveyTableTest {
  double statistic; /**< Test statistic. */
  double df1;       /**< Numerator (or chi-square) degrees of freedom. */
  double df2;       /**< Denominator degrees of freedom; infinity for a chi-square reference. */
  double p_value;   /**< Upper-tail p-value. */
} datamunge_stats_SurveyTableTest;

/** @brief All table tests (C++ SurveyTableTests); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_SurveyTableTests {
  size_t rows;             /**< Row categories observed. */
  size_t cols;             /**< Column categories observed. */
  double* proportions;     /**< rows * cols cell proportions, row index fastest. */
  double pearson;          /**< Pearson X^2 rescaled to the sample size. */
  double naive_p_value;    /**< Unadjusted chi-square p-value. */
  size_t design_effect_count; /**< (rows - 1)(cols - 1). */
  double* design_effects;  /**< Generalized design-effect eigenvalues, decreasing. */
  double design_df;        /**< Design degrees of freedom. */
  datamunge_stats_SurveyTableTest first_order;   /**< Rao-Scott first order (chi-square). */
  datamunge_stats_SurveyTableTest second_order;  /**< Rao-Scott second order (F). */
  datamunge_stats_SurveyTableTest wald;          /**< Wald F. */
  datamunge_stats_SurveyTableTest adjusted_wald; /**< Adjusted Wald F. */
} datamunge_stats_SurveyTableTests;

/** @brief Releases the result arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_SurveyTableTests_clear(datamunge_stats_SurveyTableTests* t);

/** @brief Tests independence of two categorical variables under the design.
 *  @param rows Row category per unit (any labels; observed labels are coded in increasing order).
 *  @param cols Column category per unit.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (singular contrasts or Wald covariance),
 *          NO_MEMORY or a survey or distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_table_test(const datamunge_stats_SurveyDesign* design,
                                                                   const size_t* rows, size_t rows_size,
                                                                   const size_t* cols, size_t cols_size,
                                                                   datamunge_stats_SurveyTableTests* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVEY_TABLES_H */
