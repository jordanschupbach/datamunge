/** @file enas_controller_test.c
 *  @brief Native autoregressive update and argument checks. */
#include <datamunge/nn/enas_controller.h>
#include "../check.h"

int main(void) {
  datamunge_nn_EnasController state = {0};
  CHECK(datamunge_nn_enas_probability(0) == 0.5);
  CHECK(datamunge_nn_enas_probability(INFINITY) == 1);
  CHECK(datamunge_nn_enas_probability(-INFINITY) == 0);
  CHECK_OK(datamunge_nn_enas_policy_update(&state, (int[]){0, 1}, 2, 1, 0.5));
  CHECK(state.logits[0] == -1 && state.logits[1] == 1 && state.logits[2] == 0 && state.baseline == 1);
  CHECK_OK(datamunge_nn_enas_policy_update(&state, (int[]){1, 0}, 3, 0.5, 0.75));
  CHECK_NEAR(state.logits[0], -datamunge_nn_enas_probability(-1), 1e-15);
  CHECK(state.logits[1] == 1 && state.logits[2] == -0.5 && state.baseline == 1.5);
  CHECK_STATUS(datamunge_nn_enas_policy_update(&state, (int[]){1, 2}, 3, 0.5, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_enas_policy_update(&state, (int[]){1, 0}, 3, 0.5, NAN),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(state.logits[1] == 1 && state.logits[2] == -0.5 && state.baseline == 1.5);
  return check_finish();
}
