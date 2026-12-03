/** @file survey_tables_test.c
 *  @brief C tests for design-based two-way table tests. */
#include <datamunge/stats/survey_tables.h>

#include "../check.h"

int main(void) {
  /* 24 units, unit weights, simple random sampling: a 2 x 2 table. */
  double w[24];
  size_t rows[24], cols[24];
  for (int i = 0; i < 24; ++i) {
    w[i] = 1;
    rows[i] = i % 2 ? 10 : 20;
    cols[i] = (i % 3 == 0) ? 1 : 2;
  }
  datamunge_stats_SurveyDesign d = {w, 24, NULL, 0, NULL, 0, NULL, 0, DATAMUNGE_STATS_LONELY_PSU_FAIL, 0.95};
  datamunge_stats_SurveyTableTests t;
  CHECK_OK(datamunge_stats_survey_table_test(&d, rows, 24, cols, 24, &t));
  CHECK(t.rows == 2 && t.cols == 2 && t.design_effect_count == 1);
  CHECK_NEAR(t.design_df, 23, 0);
  double sum = 0;
  for (int k = 0; k < 4; ++k) sum += t.proportions[k];
  CHECK_NEAR(sum, 1, 1e-15);
  /* Rows alternate and columns follow i mod 3: exactly independent in this sample. */
  CHECK_NEAR(t.pearson, 0, 1e-12);
  CHECK_NEAR(t.naive_p_value, 1, 0);
  CHECK(t.first_order.df2 == INFINITY && t.wald.df2 == 23 && t.adjusted_wald.df2 == 23);
  CHECK(t.design_effects[0] > 0);
  datamunge_stats_SurveyTableTests_clear(&t);
  CHECK(t.proportions == NULL);

  /* Strong association. */
  for (int i = 0; i < 24; ++i) cols[i] = (rows[i] == 10) == (i % 5 != 0);
  CHECK_OK(datamunge_stats_survey_table_test(&d, rows, 24, cols, 24, &t));
  CHECK(t.pearson > 5 && t.first_order.p_value < 0.01 && t.wald.p_value < 0.01);
  datamunge_stats_SurveyTableTests_clear(&t);

  for (int i = 0; i < 24; ++i) cols[i] = 4;
  CHECK_STATUS(datamunge_stats_survey_table_test(&d, rows, 24, cols, 24, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey_table_test: need at least two observed categories in each variable");
  CHECK_STATUS(datamunge_stats_survey_table_test(&d, rows, 23, cols, 24, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey_table_test: need a row and column category per unit");
  return check_finish();
}
