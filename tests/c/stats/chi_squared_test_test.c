/** @file chi_squared_test_test.c
 *  @brief C tests for stats/chi_squared_test.h (closed forms and error messages). */
#include "../check.h"

#include <datamunge/stats/chi_squared_test.h>

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  const double flat[2] = {10, 10}, skew[2] = {25, 15}, half[2] = {.5, .5};
  const double table[4] = {10, 10, 10, 10}, t2[4] = {20, 10, 5, 15}, t3[6] = {1, 2, 3, 4, 5, 6};

  CHECK_OK(datamunge_stats_chi_squared_goodness_of_fit(flat, 2, NULL, 0, &r));
  CHECK(r.statistic == 0 && r.parameter1 == 1 && r.p_value == 1);
  CHECK_STR(r.method, "Chi-squared test for given probabilities");
  CHECK_OK(datamunge_stats_chi_squared_goodness_of_fit(skew, 2, half, 2, &r));
  CHECK_NEAR(r.statistic, 2.5, 1e-12);
  CHECK_NEAR(r.p_value, 0.11384629800665805, 1e-12);

  CHECK_OK(datamunge_stats_power_divergence_test(skew, 2, half, 2, 1, 0, &r));
  CHECK_NEAR(r.statistic, 2.5, 1e-12);
  CHECK_STR(r.method, "Cressie-Read power-divergence test");
  CHECK_OK(datamunge_stats_power_divergence_test(skew, 2, NULL, 0, 0, 0, &r));
  CHECK_NEAR(r.statistic, 2 * (25 * log(25 / 20.0) + 15 * log(15 / 20.0)), 1e-12); /* G statistic */
  CHECK_STATUS(datamunge_stats_power_divergence_test(skew, 2, NULL, 0, 0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power_divergence_test: invalid power or degrees of freedom");

  CHECK_OK(datamunge_stats_chi_squared_test_independence(table, 4, 2, 2, 1, &r));
  CHECK(r.statistic == 0 && r.parameter1 == 1);
  CHECK_STR(r.method, "Pearson's Chi-squared test with Yates' continuity correction");
  CHECK_OK(datamunge_stats_chi_squared_test_independence(t2, 4, 2, 2, 0, &r));
  CHECK_NEAR(r.statistic, 50.0 / 6.0, 1e-12); /* expected 15, 15, 10, 10: 25/15 * 2 + 25/10 * 2 */
  CHECK_STR(r.method, "Pearson's Chi-squared test");
  CHECK_OK(datamunge_stats_chi_squared_test_independence(t3, 6, 2, 3, 1, &r));
  CHECK(r.parameter1 == 2);

  CHECK_STATUS(datamunge_stats_chi_squared_goodness_of_fit(flat, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chi_squared_goodness_of_fit: need at least 2 categories");
  CHECK_STATUS(datamunge_stats_chi_squared_goodness_of_fit(flat, 2, half, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chi_squared_goodness_of_fit: expected_probabilities size mismatch");
  CHECK_STATUS(datamunge_stats_chi_squared_goodness_of_fit(flat, 2, flat, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chi_squared: probabilities must sum to one");
  CHECK_STATUS(datamunge_stats_chi_squared_test_independence(t3, 6, 2, 2, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chi_squared_test_independence: table size must equal nrows * ncols");
  {
    const double zero_row[4] = {0, 0, 1, 2};
    CHECK_STATUS(datamunge_stats_chi_squared_test_independence(zero_row, 4, 2, 2, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "chi_squared: positive margins required");
  }
  CHECK_STR(r.method, "Pearson's Chi-squared test"); /* untouched on failure */
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
