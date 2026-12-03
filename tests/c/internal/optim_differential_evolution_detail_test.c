/* C tests for the private src/datamunge/optim/differential_evolution_detail.h. */
#include "../../../src/datamunge/optim/differential_evolution_detail.h"

#include "../check.h"

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

int main(void) {
  static datamunge_random_MersenneTwister64 e;
  datamunge_random_MersenneTwister64_seed(&e, 3);
  datamunge_random_Source s = datamunge_random_source(mt_next, &e);
  size_t out[5];
  for (int rep = 0; rep < 500; ++rep) {
    CHECK_OK(datamunge_optim_random_distinct_indices(&s, 6, 2, 5, out));
    for (int i = 0; i < 5; ++i) {
      CHECK(out[i] < 6 && out[i] != 2);
      for (int j = 0; j < i; ++j) CHECK(out[i] != out[j]);
    }
  }
  CHECK_OK(datamunge_optim_random_distinct_indices(&s, 10, 0, 2, out));
  CHECK(out[2] == 0 && out[3] == 0 && out[4] == 0);
  CHECK_STATUS(datamunge_optim_random_distinct_indices(&s, 3, 1, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_optim_random_distinct_indices(&s, 30, 1, 6, out), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
