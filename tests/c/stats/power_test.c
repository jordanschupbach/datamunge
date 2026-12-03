/** @file power_test.c
 *  @brief C tests for power and sample-size calculations. */
#include <datamunge/stats/power.h>

#include "../check.h"

int main(void) {
  const datamunge_stats_Alternative two = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  double p = 0;
  /* Zero effect: power equals the level. */
  CHECK_OK(datamunge_stats_one_sample_t_test_power(10, 0, 0.05, two, &p));
  CHECK_NEAR(p, 0.05, 0);
  CHECK_OK(datamunge_stats_one_sample_t_test_power(20, 0.8, 0.05, two, &p));
  CHECK(p > 0.92 && p < 0.93); /* R power.t.test(n=20, delta=.8, type="one.sample"): 0.924 */
  CHECK_OK(datamunge_stats_pooled_t_test_power(20, 20, 0.8, 0.05, two, &p));
  CHECK_NEAR(p, 0.6934, 1e-3); /* R power.t.test(n=20, delta=.8) */
  CHECK_STATUS(datamunge_stats_one_sample_t_test_power(1, 0.5, 0.05, two, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one-sample t-test power: need at least two observations");

  size_t n = 0, a = 0, b = 0;
  CHECK_OK(datamunge_stats_one_sample_t_test_sample_size(0.5, 0.8, 0.05, two, &n));
  CHECK(n == 34); /* R: n = 33.37 */
  CHECK_OK(datamunge_stats_pooled_t_test_sample_size(0.5, 0.8, 1, 1, 0.05, two, &a, &b));
  CHECK(a == 64 && b == 64);
  CHECK_OK(datamunge_stats_pooled_t_test_sample_size(0.5, 0.8, 4, 2, 0.05, two, &a, &b));
  CHECK(a == 2 * b);
  CHECK_STATUS(datamunge_stats_one_sample_t_test_sample_size(0.5, 0.8, 0.05, DATAMUNGE_STATS_ALTERNATIVE_LESS, &n),
               DATAMUNGE_DOMAIN_ERROR);

  const double means[] = {0, 0, 1};
  const size_t sizes[] = {10, 10, 10};
  CHECK_OK(datamunge_stats_one_way_anova_power(means, 3, sizes, 3, 1, 0.05, &p));
  CHECK(p > 0.5 && p < 1);
  const double flat[] = {2, 2, 2};
  CHECK_OK(datamunge_stats_one_way_anova_power(flat, 3, sizes, 3, 1, 0.05, &p));
  CHECK_NEAR(p, 0.05, 0);

  CHECK_OK(datamunge_stats_two_proportion_power(100, 100, 0.5, 0.5, 0.5, 0.5, 0.05, two, &p));
  CHECK_NEAR(p, 0.05, 0);
  CHECK_OK(datamunge_stats_two_proportion_power(100, 100, 0.3, 0.3, 0.5, 0.3, 0.05, two, &p));
  CHECK(p > 0.8 && p < 0.9);
  CHECK_OK(datamunge_stats_two_proportion_sample_size(0.3, 0.3, 0.5, 0.3, 0.8, 1, 1, 0.05, two, &a, &b));
  CHECK(a == b && a > 50 && a < 120);
  CHECK_STATUS(datamunge_stats_two_proportion_power(10, 10, 1.5, 0.3, 0.5, 0.3, 0.05, two, &p),
               DATAMUNGE_INVALID_ARGUMENT);

  /* Schoenfeld: 4 (z_{.975} + z_{.8})^2 / log(2)^2 = 65.3 -> 66. */
  CHECK_OK(datamunge_stats_schoenfeld_event_count(2, 0.5, 0.8, 0.05, two, &n));
  CHECK(n == 66);
  CHECK_OK(datamunge_stats_schoenfeld_event_count(2, 0.5, 0.01, 0.05, two, &n));
  CHECK(n == 0);

  const size_t clusters[] = {10, 10};
  datamunge_stats_ClusterDesignEffect de;
  CHECK_OK(datamunge_stats_cluster_design_effect(clusters, 2, 0.1, &de));
  CHECK_NEAR(de.design_effect, 1.9, 1e-12);
  CHECK_NEAR(de.effective_sample_size, 20 / 1.9, 1e-12);
  datamunge_stats_ClusterRandomizedPower cp;
  CHECK_OK(datamunge_stats_cluster_randomized_mean_power(clusters, 2, clusters, 2, 0, 0, 0.05, two, &cp));
  CHECK_NEAR(cp.power, 0.05, 0);
  CHECK_OK(datamunge_stats_cluster_randomized_proportion_power(clusters, 2, clusters, 2, 0.05, 0.3, 0.3, 0.6, 0.3,
                                                               0.05, two, &cp));
  CHECK(cp.power > 0.05 && cp.power < 1);
  CHECK_STATUS(datamunge_stats_cluster_design_effect(clusters, 0, 0.1, &de), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
