/** @file pairwise_test_test.c
 *  @brief C tests of the pairwise t tests (datamunge/stats/pairwise_test.h).
 */
#include <datamunge/stats/pairwise_test.h>

#include "../check.h"

int main(void) {
  const double a[] = {1, 2, 3}, b[] = {4, 5, 6}, c[] = {2, 4, 9, 1};
  const double* samples[] = {a, b, c};
  const size_t sizes[] = {3, 3, 4};
  double est[3], stat[3], df[3], p[3], adj[3];
  const datamunge_stats_PairwiseTTestColumns out = {est, stat, df, p, adj};

  /* Two groups, pooled: diff 3, pooled variance 1, se sqrt(2/3). */
  CHECK_OK(datamunge_stats_pairwise_t_test_groups(samples, sizes, 2, DATAMUNGE_STATS_P_ADJUST_NONE, 1,
                                                  DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &out));
  CHECK_NEAR(est[0], 3.0, 1e-15);
  CHECK_NEAR(stat[0], 3.0 / sqrt(2.0 / 3.0), 1e-12);
  CHECK_NEAR(df[0], 4.0, 0);
  CHECK(p[0] > 0.02 && p[0] < 0.025); /* 2 P(T_4 > 3.674) = 0.0213 */
  CHECK(adj[0] == p[0]);

  /* Three groups, Bonferroni: adjusted = min(1, 3 p); rows b-a, c-a, c-b. */
  CHECK_OK(datamunge_stats_pairwise_t_test_groups(samples, sizes, 3, DATAMUNGE_STATS_P_ADJUST_BONFERRONI, 1,
                                                  DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &out));
  CHECK_NEAR(est[0], 3.0, 1e-15);
  CHECK_NEAR(est[1], 2.0, 1e-15);
  CHECK_NEAR(est[2], -1.0, 1e-15);
  CHECK(df[0] == 7.0 && df[2] == 7.0);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(adj[i], p[i] * 3 < 1 ? p[i] * 3 : 1, 1e-15);

  /* Welch tests: per-pair degrees of freedom. */
  CHECK_OK(datamunge_stats_pairwise_t_test_groups(samples, sizes, 3, DATAMUNGE_STATS_P_ADJUST_HOLM, 0,
                                                  DATAMUNGE_STATS_ALTERNATIVE_LESS, &out));
  CHECK_NEAR(df[0], 4.0, 1e-12);
  CHECK(df[1] != df[0]);
  CHECK(p[0] > 0.9);

  CHECK_STATUS(datamunge_stats_pairwise_t_test_groups(samples, sizes, 1, DATAMUNGE_STATS_P_ADJUST_HOLM, 1,
                                                      DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pairwise_t_test: need at least two groups");
  CHECK_STATUS(datamunge_stats_pairwise_t_test_groups(samples, sizes, 3, DATAMUNGE_STATS_P_ADJUST_HOLM, 1,
                                                      (datamunge_stats_Alternative)7, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: invalid alternative");
  const double one[] = {1}, two[] = {2};
  const double* singles[] = {one, two};
  const size_t ones[] = {1, 1};
  CHECK_STATUS(datamunge_stats_pairwise_t_test_groups(singles, ones, 2, DATAMUNGE_STATS_P_ADJUST_HOLM, 1,
                                                      DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pairwise_t_test: no residual degrees of freedom");
  const double flat[] = {1, 1};
  const double* flats[] = {flat, flat};
  const size_t twos[] = {2, 2};
  CHECK_STATUS(datamunge_stats_pairwise_t_test_groups(flats, twos, 2, DATAMUNGE_STATS_P_ADJUST_HOLM, 1,
                                                      DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pairwise_t_test: pooled variance must be positive and finite");
  return check_finish();
}
