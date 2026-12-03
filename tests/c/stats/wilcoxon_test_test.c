/** @file wilcoxon_test_test.c
 *  @brief C tests of the Wilcoxon signed-rank and rank-sum tests. */
#include "../check.h"

#include <datamunge/stats/wilcoxon_test.h>

#include <math.h>

int main(void) {
  const double x[] = {1.1, 2.2, -0.5, 3.3};
  const double a[] = {1, 2};
  const double b[] = {3, 4, 5};
  const double zeros[] = {0, 0, 0};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_wilcoxon_signed_rank_test(x, 4, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 9.0, 0);
  CHECK_NEAR(r.p_value, erfc(((9.0 - 5.0 - 0.5) / sqrt(7.5)) / sqrt(2.0)), 1e-12);
  CHECK_STR(r.method, "Wilcoxon signed rank test with continuity correction");
  CHECK_OK(datamunge_stats_wilcoxon_signed_rank_test(x, 4, 0.0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.p_value, 0.5 * erfc(((9.0 - 5.0 - 0.5) / sqrt(7.5)) / sqrt(2.0)), 1e-12);

  CHECK_OK(datamunge_stats_wilcoxon_rank_sum_test(a, 2, b, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 0.0, 0);
  CHECK_NEAR(r.p_value, erfc(((3.0 - 0.5) / sqrt(3.0)) / sqrt(2.0)), 1e-12);
  CHECK_STR(r.method, "Wilcoxon rank sum test with continuity correction");

  CHECK_STATUS(datamunge_stats_wilcoxon_signed_rank_test(zeros, 3, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  CHECK_STATUS(datamunge_stats_wilcoxon_signed_rank_test(x, 4, INFINITY, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wilcoxon: mu must be finite");
  CHECK_STATUS(datamunge_stats_wilcoxon_rank_sum_test(zeros, 2, zeros, 1, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wilcoxon: rank variance is zero");
  CHECK_STR(r.method, "Wilcoxon rank sum test with continuity correction");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
