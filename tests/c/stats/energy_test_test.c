/** @file energy_test_test.c
 *  @brief C tests for datamunge/stats/energy_test.h.
 */
#include "../check.h"

#include <datamunge/stats/energy_test.h>
#include <string.h>

int main(void) {
  const double a[3] = {0, 1, 2}, b[3] = {10, 11, 12};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_energy_distance_test_exact(a, 3, 1, 3, b, 3, 1, 3, 100000, &r));
  CHECK(r.parameter1 == 20 && r.parameter2 == 2);
  CHECK_NEAR(r.p_value, 0.1, 1e-15);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK(r.statistic > 0 && r.estimate1 > 0);
  CHECK(strcmp(r.method, "Exact pooled-label energy test") == 0);
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_STATUS(datamunge_stats_energy_distance_test_exact(a, 3, 1, 3, b, 3, 1, 3, 10, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_stats_energy_distance_test_exact(a, 3, 1, 3, b, 3, 1, 3, 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "energy test: exact assignment cap must be positive");
  CHECK_STATUS(datamunge_stats_energy_distance_test_exact(a, 3, 1, 2, b, 3, 1, 3, 100, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "energy test: matrix dimensions do not match its storage");
  CHECK_STATUS(datamunge_stats_energy_distance_test_exact(a, 3, 1, 3, b, 1, 3, 3, 100, &r),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 3);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  CHECK_OK(datamunge_stats_energy_distance_test(a, 3, 1, 3, b, 3, 1, 3, 99, &source, &r));
  CHECK(r.parameter1 == 99 && r.parameter2 >= 1 && r.parameter2 < 30);
  CHECK_NEAR(r.p_value, (1 + r.parameter2) / 100, 1e-15);
  CHECK(strcmp(r.method, "Simulated pooled-label energy test") == 0);
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_STATUS(datamunge_stats_energy_distance_test(a, 3, 1, 3, b, 3, 1, 3, 0, &source, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
