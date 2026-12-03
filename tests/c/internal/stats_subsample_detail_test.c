/* C tests for the private src/datamunge/stats/subsample_detail.h. */
#include "../../../src/datamunge/stats/subsample_detail.h"

#include "../check.h"

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

int main(void) {
  static datamunge_random_MersenneTwister64 e;
  datamunge_random_MersenneTwister64_seed(&e, 7);
  datamunge_random_Source s = datamunge_random_source(mt_next, &e);
  size_t idx[50];
  int hits[50] = {0};
  for (int rep = 0; rep < 200; ++rep) {
    CHECK_OK(datamunge_stats_subsample_draw_rows(idx, 50, 10, &s));
    for (int i = 1; i < 10; ++i) CHECK(idx[i - 1] < idx[i]); /* distinct, ascending */
    for (int i = 0; i < 10; ++i) {
      CHECK(idx[i] < 50);
      ++hits[idx[i]];
    }
  }
  int covered = 0;
  for (int i = 0; i < 50; ++i) covered += hits[i] > 0;
  CHECK(covered == 50);
  CHECK_OK(datamunge_stats_subsample_draw_rows(idx, 5, 5, &s));
  for (int i = 0; i < 5; ++i) CHECK(idx[i] == (size_t)i);
  CHECK_OK(datamunge_stats_subsample_draw_rows(idx, 0, 0, &s));
  CHECK_STATUS(datamunge_stats_subsample_draw_rows(idx, 3, 4, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
