/** @file population_based_training_test.c
 *  @brief C tests for datamunge/optim/population_based_training.h. */
#include <datamunge/optim/population_based_training.h>

#include "../check.h"

int main(void) {
  const double losses[6] = {3.0, 1.0, 5.0, 1.0, 4.0, 0.5};
  size_t sources[6];
  /* Order by loss: 5 (0.5), 1, 3 (tie kept in order), 0, 4, 2. */
  CHECK_OK(datamunge_optim_population_sources(losses, 6, 2, sources));
  CHECK(sources[0] == 0 && sources[1] == 1 && sources[3] == 3 && sources[5] == 5);
  CHECK(sources[4] == 5); /* second worst receives the best */
  CHECK(sources[2] == 1); /* worst receives the second best */
  CHECK_OK(datamunge_optim_population_sources(losses, 6, 0, sources));
  for (size_t i = 0; i < 6; ++i) CHECK(sources[i] == i);
  CHECK_OK(datamunge_optim_population_sources(losses, 1, 0, sources));
  CHECK(sources[0] == 0);

  CHECK_STATUS(datamunge_optim_population_sources(losses, 6, 4, sources), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid population losses or replacement count");
  CHECK_STATUS(datamunge_optim_population_sources(losses, 0, 0, sources), DATAMUNGE_INVALID_ARGUMENT);
  const double bad[2] = {1.0, NAN};
  CHECK_STATUS(datamunge_optim_population_sources(bad, 2, 1, sources), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
