/* C tests for datamunge/stats/pps_sampling.h. */
#include <datamunge/stats/pps_sampling.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Sizes 1, 2, 3, 4, 10 with n = 2: unit 4 reaches 1 and is certain; the rest share one draw. */
  const double sizes[] = {1, 2, 3, 4, 10};
  double pi[5];
  CHECK_OK(datamunge_stats_inclusion_probabilities(sizes, 5, 2, pi));
  CHECK(pi[4] == 1.0);
  CHECK_NEAR(pi[0], .1, 1e-15);
  CHECK_NEAR(pi[3], .4, 1e-15);
  CHECK_STATUS(datamunge_stats_inclusion_probabilities(sizes, 5, 6, pi), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "inclusion_probabilities: need 0 < n <= number of positive sizes");

  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 7);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  const double incl[] = {.2, .5, .8, .5, 1.0};
  size_t sample[5], count = 0;
  for (int method = 0; method <= 4; ++method) {
    for (int rep = 0; rep < 20; ++rep) {
      CHECK_OK(datamunge_stats_pps_sample(incl, 5, (datamunge_stats_PpsMethod)method, &source, sample, &count));
      int sorted = 1, has_certain = 0;
      for (size_t i = 0; i < count; ++i) {
        if (i && sample[i - 1] >= sample[i]) sorted = 0;
        if (sample[i] == 4) has_certain = 1;
      }
      if (!(count == 3 && sorted && has_certain)) CHECK(count == 3 && sorted && has_certain);
    }
  }
  CHECK(count == 3);
  CHECK_STATUS(datamunge_stats_pps_sample(incl, 5, (datamunge_stats_PpsMethod)9, &source, sample, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pps_sample: unknown method");
  const double bad[] = {.5, .6};
  CHECK_STATUS(datamunge_stats_pps_sample(bad, 2, DATAMUNGE_STATS_PPS_PIVOTAL, &source, sample, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pps_sample: inclusion probabilities must sum to an integer");
  CHECK_STATUS(datamunge_stats_pps_sample(bad, 0, DATAMUNGE_STATS_PPS_PIVOTAL, &source, sample, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pps_sample: need at least one unit");

  /* Joint inclusion: rows of a fixed-size design sum to (n - 1) pi_k + pi_k = n pi_k. */
  double joint[25];
  CHECK_OK(datamunge_stats_sampford_joint_inclusion(incl, 5, joint));
  for (int k = 0; k < 5; ++k) {
    double row = 0;
    for (int l = 0; l < 5; ++l) row += joint[k * 5 + l];
    CHECK_NEAR(row, 3 * incl[k], 1e-12);
  }
  CHECK(joint[0 * 5 + 1] > 0);
  CHECK_OK(datamunge_stats_systematic_joint_inclusion(incl, 5, joint));
  for (int k = 0; k < 5; ++k) {
    double row = 0;
    for (int l = 0; l < 5; ++l) row += joint[k * 5 + l];
    CHECK_NEAR(row, 3 * incl[k], 1e-12);
  }
  CHECK_STATUS(datamunge_stats_systematic_joint_inclusion(bad, 2, joint), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "systematic_joint_inclusion: inclusion probabilities must sum to an integer");
  return check_finish();
}
