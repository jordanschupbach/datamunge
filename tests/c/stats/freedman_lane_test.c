/** @file freedman_lane_test.c
 *  @brief C tests for the Freedman-Lane permutation test (freedman_lane.h). */
#include <datamunge/stats/freedman_lane.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* y = x exactly plus noise orthogonal to (1, x): a strong effect. */
  const double y[8] = {1.1, 1.9, 3.2, 3.8, 5.1, 5.9, 7.05, 7.95};
  const double one[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const double x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 42);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_freedman_lane_test(y, 8, datamunge_cmat_f64_of(one, 8, 1), datamunge_cmat_f64_of(x, 8, 1),
                                              199, &rng, &r));
  CHECK(r.statistic > 100);
  CHECK(r.parameter1 == 1 && r.parameter2 == 6);
  CHECK(r.p_value >= 1.0 / 200 && r.p_value < 0.05);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK_STR(r.method, "Freedman–Lane partial F permutation test");
  /* p-value lies on the (1 + extreme) / (1 + draws) grid. */
  const double scaled = r.p_value * 200;
  CHECK_NEAR(scaled, floor(scaled + 0.5), 1e-9);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_freedman_lane_test(y, 8, datamunge_cmat_f64_of(one, 8, 1), datamunge_cmat_f64_of(x, 8, 1),
                                                  0, &rng, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Freedman–Lane: invalid design dimensions or permutation count");
  const double zero[8] = {0};
  CHECK_STATUS(datamunge_stats_freedman_lane_test(y, 8, datamunge_cmat_f64_of(one, 8, 1),
                                                  datamunge_cmat_f64_of(zero, 8, 1), 9, &rng, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Freedman–Lane: design has a zero column");
  CHECK_STATUS(datamunge_stats_freedman_lane_test(y, 8, datamunge_cmat_f64_of(one, 8, 1),
                                                  datamunge_cmat_f64_of(one, 8, 1), 9, &rng, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Freedman–Lane: rank-deficient design");
  CHECK_STATUS(datamunge_stats_freedman_lane_test(one, 8, datamunge_cmat_f64_of(one, 8, 1),
                                                  datamunge_cmat_f64_of(x, 8, 1), 9, &rng, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Freedman–Lane: no reduced-model residual variation");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
