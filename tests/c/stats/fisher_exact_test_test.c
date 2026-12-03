/** @file fisher_exact_test_test.c
 *  @brief C tests of Fisher's exact 2x2 test. */
#include "../check.h"

#include <datamunge/stats/fisher_exact_test.h>

#include <math.h>
#include <stdint.h>

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_fisher_exact_test_2x2(3, 1, 1, 3, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.p_value, 17.0 / 70.0, 1e-12);
  CHECK_NEAR(r.statistic, 3, 0);
  CHECK_NEAR(r.estimate1, 9, 1e-15);
  CHECK_STR(r.method, "Fisher's Exact Test for Count Data");
  CHECK_OK(datamunge_stats_fisher_exact_test_2x2(3, 1, 1, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.p_value, 34.0 / 70.0, 1e-12);
  CHECK_OK(datamunge_stats_fisher_exact_test_2x2(3, 1, 1, 3, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r));
  CHECK_NEAR(r.p_value, 69.0 / 70.0, 1e-12);
  CHECK_OK(datamunge_stats_fisher_exact_test_2x2(2, 0, 0, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(isinf(r.estimate1));
  CHECK_OK(datamunge_stats_fisher_exact_test_2x2(0, 0, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(isnan(r.estimate1));
  CHECK_NEAR(r.p_value, 1.0, 0);
  CHECK_STATUS(datamunge_stats_fisher_exact_test_2x2(SIZE_MAX, 1, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fisher_exact_test_2x2: count total overflow");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
