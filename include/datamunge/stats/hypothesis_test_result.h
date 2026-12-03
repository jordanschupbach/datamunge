/** @file hypothesis_test_result.h
 *  @brief Shared test alternatives and the htest-style result record of classical inference.
 *
 *  C++: datamunge/stats/hypothesis_test_result.hpp (Alternative, HypothesisTestResult) holds the
 *  same fields; the C record owns its method text, released by
 *  datamunge_stats_HypothesisTestResult_clear().
 */
#ifndef DATAMUNGE_STATS_HYPOTHESIS_TEST_RESULT_H
#define DATAMUNGE_STATS_HYPOTHESIS_TEST_RESULT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Prespecified tail of a test's null reference, like R's `alternative`. */
typedef enum datamunge_stats_Alternative {
  DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED = 0, /**< Both directions. */
  DATAMUNGE_STATS_ALTERNATIVE_LESS = 1,      /**< Lower signed-effect tail (KS: ECDF below reference). */
  DATAMUNGE_STATS_ALTERNATIVE_GREATER = 2    /**< Upper signed-effect tail (KS: ECDF above reference). */
} datamunge_stats_Alternative;

/** @brief Hypothesis-test result, analogous to R's htest list. Unused numeric fields are zero. */
typedef struct datamunge_stats_HypothesisTestResult {
  double statistic;                        /**< Test-specific statistic. */
  double parameter1;                       /**< Primary df or count parameter. */
  double parameter2;                       /**< Secondary df/count parameter, or zero. */
  double p_value;                          /**< Unadjusted null-reference p-value. */
  double estimate1;                        /**< First test-specific estimate. */
  double estimate2;                        /**< Second estimate when applicable. */
  double conf_int_lower;                   /**< Lower confidence bound (if has_conf_int). */
  double conf_int_upper;                   /**< Upper confidence bound (if has_conf_int). */
  int has_conf_int;                        /**< Whether the bounds were computed. */
  datamunge_stats_Alternative alternative; /**< Tail requested by the caller. */
  char* method;                            /**< Owned NUL-terminated method label (datamunge_alloc), or NULL. */
} datamunge_stats_HypothesisTestResult;

/** @brief A zeroed result (two-sided, no method). */
DATAMUNGE_C_API datamunge_stats_HypothesisTestResult datamunge_stats_HypothesisTestResult_init(void);

/** @brief Replaces the method label with a copy of @p method.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY (the old label is kept). */
DATAMUNGE_C_API datamunge_status datamunge_stats_HypothesisTestResult_set_method(
    datamunge_stats_HypothesisTestResult* result, datamunge_text method);

/** @brief Releases the method label and zeroes @p result (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_HypothesisTestResult_clear(datamunge_stats_HypothesisTestResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HYPOTHESIS_TEST_RESULT_H */
