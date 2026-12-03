/** @file restricted_randomization_test.c
 *  @brief C tests of blocked randomization tests and intervals. */
#include "../check.h"

#include <datamunge/stats/restricted_randomization.h>

#include <math.h>

int main(void) {
  const double y[] = {1.0, 3.0, 2.0, 6.0, 10.0, 14.0};
  const bool t[] = {false, true, false, true, false, true};
  const size_t blocks[] = {5, 5, 9, 9, 2, 2};
  const bool bad[] = {true, true, false, true, false, true};
  datamunge_stats_RestrictedRandomization r = {0};
  datamunge_stats_HypothesisTestResult h = datamunge_stats_HypothesisTestResult_init();
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source source;
  double lo = 0, hi = 0;
  size_t i;

  CHECK_OK(datamunge_stats_restricted_randomization(y, 6, t, 6, blocks, 6, 1000, NULL, &r));
  CHECK(r.count == 8);
  CHECK_NEAR((double)r.estimate, (2.0 + 4.0 + 4.0) / 3.0, 1e-15);
  for (i = 1; i < r.count; ++i) CHECK(r.starts[i - 1] <= r.starts[i] && r.ends[i - 1] <= r.ends[i]);
  CHECK_OK(datamunge_stats_RestrictedRandomization_test(&r, 0, &h));
  CHECK_STR(h.method, "Exact blocked randomization test");
  CHECK(h.parameter1 == 8);
  CHECK_NEAR(h.p_value, h.parameter2 / 8, 0);
  CHECK_NEAR(h.p_value, 0.25, 1e-15);
  CHECK_NEAR(h.statistic, 10.0 / 3.0, 1e-15);
  CHECK_OK(datamunge_stats_RestrictedRandomization_confidence_interval(&r, 0.5, &lo, &hi));
  CHECK(lo <= h.estimate1 && h.estimate1 <= hi);
  CHECK_OK(datamunge_stats_RestrictedRandomization_confidence_interval(&r, 0.95, &lo, &hi));
  CHECK(isinf(lo) && isinf(hi));
  CHECK_STATUS(datamunge_stats_RestrictedRandomization_test(&r, NAN, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "restricted randomization: null effect must be finite");
  datamunge_stats_RestrictedRandomization_clear(&r);
  CHECK(r.starts == NULL && r.count == 0);

  CHECK_STATUS(datamunge_stats_restricted_randomization(y, 6, t, 6, blocks, 6, 7, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "restricted randomization: exact assignment limit exceeded");
  CHECK(r.starts == NULL);
  CHECK_STATUS(datamunge_stats_restricted_randomization(y, 6, bad, 6, blocks, 6, 100, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "restricted randomization: each block must contain both arms");
  CHECK_STATUS(datamunge_stats_restricted_randomization(y, 6, t, 5, blocks, 6, 100, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_random_SplitMix64_seed(&engine, 11);
  source = datamunge_random_SplitMix64_source(&engine);
  CHECK_OK(datamunge_stats_restricted_randomization(y, 6, t, 6, blocks, 6, 200, &source, &r));
  CHECK(r.count == 200 && r.simulated);
  CHECK_OK(datamunge_stats_RestrictedRandomization_test(&r, 0, &h));
  CHECK_STR(h.method, "Monte Carlo blocked randomization test");
  CHECK_NEAR(h.p_value, (h.parameter2 + 1) / 201, 1e-15);
  CHECK(h.p_value > 0.1 && h.p_value < 0.45);
  datamunge_stats_RestrictedRandomization_clear(&r);
  datamunge_stats_HypothesisTestResult_clear(&h);
  datamunge_stats_RestrictedRandomization_clear(NULL);
  return check_finish();
}
