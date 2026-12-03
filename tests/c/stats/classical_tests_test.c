/* C tests for stats/classical_tests.h. */
#include <datamunge/stats/classical_tests.h>

#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  const double x[3] = {3, 4, 5}, y[3] = {1, 2, 3};
  const double sx[4] = {0, 1, 9, 10}, sy[4] = {3, 4, 6, 7}, flat[3] = {2, 2, 2};
  const double b0[3] = {1, 2, 3}, b1[3] = {2, 4, 5}, b2[2] = {1, 2}, b3[3] = {1, 1, 1};
  const int32_t q0[3] = {0, 1, 1}, q1[3] = {0, 0, 1}, q2[3] = {1, 1, 1}, q3[3] = {0, 2, 1};
  const int first[3] = {1, 1, 0}, second[3] = {0, 0, 1}, bad[3] = {1, 3, 0};
  const size_t strata[8] = {8, 2, 4, 6, 1, 0, 0, 0}, empty_strata[4] = {1, 0, 0, 0};
  datamunge_cvec_f64 blocks[2];
  datamunge_cvec_i32 qb[3];

  /* Mann-Whitney: pooled ranks 1, 2, 3.5, 3.5, 5, 6; W = 14.5 - 6 = 8.5. */
  CHECK_OK(datamunge_stats_mann_whitney_test(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 8.5, 1e-12);
  CHECK_NEAR(r.estimate1, 8.5 / 9, 1e-15);
  CHECK(r.p_value > 0 && r.p_value <= 1);
  CHECK_STATUS(datamunge_stats_mann_whitney_test(x, 0, y, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);

  /* Siegel-Tukey scores by sorted position 1, 4, 5, 8, 7, 6, 3, 2; x holds positions 0, 1, 6, 7. */
  CHECK_OK(datamunge_stats_siegel_tukey_test(sx, 4, sy, 4, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 10, 0);
  CHECK_STR(r.method, "Siegel-Tukey scale test (normal approximation)");
  /* Ansari-Bradley scores 1, 2, 3, 4, 4, 3, 2, 1. */
  CHECK_OK(datamunge_stats_ansari_bradley_test(sx, 4, sy, 4, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.statistic, 6, 0);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK_STR(r.method, "Ansari-Bradley scale test (normal approximation)");
  CHECK_STATUS(datamunge_stats_ansari_bradley_test(flat, 3, flat, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scale test: pooled scores have no variation");
  CHECK_STATUS(datamunge_stats_siegel_tukey_test(sx, 4, sy, 4, (datamunge_stats_Alternative)7, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: invalid alternative");

  /* Kendall W of two identical rankings is 1; Page L = 2 (1 + 4 + 9). */
  blocks[0] = datamunge_cvec_f64_of(b0, 3), blocks[1] = datamunge_cvec_f64_of(b1, 3);
  CHECK_OK(datamunge_stats_kendall_w_test(blocks, 2, &r));
  CHECK_NEAR(r.estimate1, 1, 1e-12);
  CHECK_STR(r.method, "Kendall concordance (Friedman chi-square reference)");
  CHECK_OK(datamunge_stats_page_trend_test(blocks, 2, &r));
  CHECK_NEAR(r.statistic, 28, 0);
  CHECK(r.parameter1 == 2 && r.parameter2 == 3 && r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK(r.p_value > 0 && r.p_value < 0.5);
  CHECK_STATUS(datamunge_stats_page_trend_test(blocks, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Page test: need at least two rows and columns");
  blocks[1] = datamunge_cvec_f64_of(b2, 2);
  CHECK_STATUS(datamunge_stats_page_trend_test(blocks, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Page test: ragged blocks");
  blocks[0] = datamunge_cvec_f64_of(b3, 3), blocks[1] = datamunge_cvec_f64_of(b3, 3);
  CHECK_STATUS(datamunge_stats_page_trend_test(blocks, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Page test: no within-block rank variation");

  /* Cochran Q. */
  qb[0] = datamunge_cvec_i32_of(q0, 3), qb[1] = datamunge_cvec_i32_of(q1, 3), qb[2] = datamunge_cvec_i32_of(q2, 3);
  CHECK_OK(datamunge_stats_cochran_q_test(qb, 3, &r));
  CHECK_STR(r.method, "Cochran Q test");
  CHECK(r.parameter1 == 2 && r.parameter2 == 3);
  qb[2] = datamunge_cvec_i32_of(q3, 3);
  CHECK_STATUS(datamunge_stats_cochran_q_test(qb, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cochran Q: outcomes must be binary");

  /* McNemar. */
  CHECK_OK(datamunge_stats_mcnemar_test(12, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.statistic == 12 && r.parameter1 == 15);
  CHECK_NEAR(r.estimate1, 0.8, 1e-15);
  CHECK_STR(r.method, "Exact McNemar test");
  CHECK_OK(datamunge_stats_mcnemar_test(0, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r));
  CHECK(r.p_value == 1 && r.estimate1 == 0);
  CHECK_STATUS(datamunge_stats_mcnemar_test(SIZE_MAX, 1, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "McNemar: discordant count overflows");
  CHECK_OK(datamunge_stats_mcnemar_test_paired(first, 3, second, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.statistic == 2 && r.parameter1 == 3);
  CHECK_STATUS(datamunge_stats_mcnemar_test_paired(first, 3, second, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "McNemar: need nonempty paired observations");
  CHECK_STATUS(datamunge_stats_mcnemar_test_paired(bad, 3, second, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "McNemar: outcomes must be binary");

  /* Mantel-Haenszel: one informative table (n = 20): residual 2, variance 9600 / 7600, OR 6. */
  CHECK_OK(datamunge_stats_mantel_haenszel_test(strata, 2, 0, &r));
  CHECK_NEAR(r.statistic, 4 / (9600.0 / 7600.0), 1e-12);
  CHECK_NEAR(r.estimate1, 6, 1e-12);
  CHECK(r.parameter1 == 1);
  CHECK_STR(r.method, "Cochran-Mantel-Haenszel test");
  CHECK_OK(datamunge_stats_mantel_haenszel_test(strata, 2, 1, &r));
  CHECK_NEAR(r.statistic, 1.5 * 1.5 / (9600.0 / 7600.0), 1e-12);
  CHECK_STR(r.method, "Cochran-Mantel-Haenszel test with continuity correction");
  CHECK_STATUS(datamunge_stats_mantel_haenszel_test(empty_strata, 1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Mantel-Haenszel: no informative strata");

  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
