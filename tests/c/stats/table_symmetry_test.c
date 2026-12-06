/** @file table_symmetry_test.c
 *  @brief Native stratified and matched-table test cases.
 */
#include <datamunge/stats/table_symmetry.h>
#include <stdint.h>
#include "../check.h"

/** @brief Exercises both paired tests, including strided rows and sparse bridges. */
static void matched_tables(datamunge_stats_HypothesisTestResult* result) {
  const size_t counts[3][6] = {{30, 0, 8, 0, 5, 0}, {2, 0, 24, 0, 10, 0}, {7, 0, 3, 0, 18, 0}};
  const datamunge_cvec_sz rows[] = {{counts[0], 3, 2}, {counts[1], 3, 2}, {counts[2], 3, 2}};
  CHECK_OK(datamunge_stats_stuart_maxwell_test(rows, 3, result));
  CHECK_NEAR(result->statistic, 1.1576354679802956, 1e-14);
  CHECK_NEAR(result->p_value, .5605607068272043, 1e-14);
  CHECK(result->parameter1 == 2 && result->estimate1 == 0);
  CHECK_STR(result->method, "Stuart–Maxwell marginal homogeneity test");
  CHECK_OK(datamunge_stats_bowker_test(rows, 3, result));
  CHECK_NEAR(result->statistic, 7.7025641025641027, 1e-14);
  CHECK_NEAR(result->p_value, .0525758968886514, 1e-14);
  CHECK(result->parameter1 == 3);
  CHECK_STR(result->method, "Bowker symmetry test");
  CHECK_STATUS(datamunge_stats_stuart_maxwell_test(rows, 2, result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "paired table: counts must form a square table");
  CHECK_STR(result->method, "Bowker symmetry test");

  const size_t sparse[4][4] = {{1, SIZE_MAX, 0, 0}, {SIZE_MAX - 1, 1, 1, 0}, {0, 0, 1, 0}, {0, 0, 0, 4}};
  datamunge_cvec_sz large[4];
  for (size_t i = 0; i < 4; ++i) large[i] = datamunge_cvec_sz_of(sparse[i], 4);
  CHECK_OK(datamunge_stats_stuart_maxwell_test(large, 4, result));
  CHECK_NEAR(result->statistic, 1, 1e-9);
  CHECK(result->parameter1 == 2);

  const size_t a[] = {1, 0}, b[] = {0, 2};
  const datamunge_cvec_sz diagonal[] = {datamunge_cvec_sz_of(a, 2), datamunge_cvec_sz_of(b, 2)};
  CHECK_OK(datamunge_stats_bowker_test(diagonal, 2, result));
  CHECK(result->statistic == 0 && result->parameter1 == 0 && result->p_value == 1);
  CHECK_OK(datamunge_stats_stuart_maxwell_test(diagonal, 2, result));
  CHECK(result->statistic == 0 && result->parameter1 == 0 && result->p_value == 1);
}

/** @brief Checks reference odds ratios and Tarone's adjustment. */
static void stratified_tables(datamunge_stats_HypothesisTestResult* result) {
  const size_t counts[5][4] = {{8, 2, 4, 6}, {5, 3, 2, 6}, {13, 2, 3, 17}, {0, 9, 4, 8}, {5, 0, 4, 0}};
  datamunge_cvec_sz strata[5];
  for (size_t i = 0; i < 5; ++i) strata[i] = datamunge_cvec_sz_of(counts[i], 4);
  CHECK_OK(datamunge_stats_breslow_day_test(strata, 5, true, result));
  CHECK_NEAR(result->statistic, 16.76936934961211, 1e-12);
  CHECK_NEAR(result->p_value, .0007882732733776489, 1e-14);
  CHECK_NEAR(result->estimate1, 3.979865771812080, 1e-14);
  CHECK(result->parameter1 == 3);
  CHECK_STR(result->method, "Tarone-adjusted Breslow–Day test");
  CHECK_OK(datamunge_stats_breslow_day_test(strata, 4, false, result));
  CHECK_NEAR(result->statistic, 17.04756910285942, 1e-12);
  CHECK_STR(result->method, "Breslow–Day test");
  strata[0].size = 3;
  CHECK_STATUS(datamunge_stats_breslow_day_test(strata, 4, false, result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Breslow–Day: expected four counts per stratum");
  CHECK_STR(result->method, "Breslow–Day test");
}

int main(void) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  matched_tables(&result);
  stratified_tables(&result);
  datamunge_stats_HypothesisTestResult_clear(&result);
  CHECK(result.method == NULL && result.statistic == 0);
  return check_finish();
}
