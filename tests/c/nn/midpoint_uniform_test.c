/** @file midpoint_uniform_test.c
 *  @brief Local MT19937 draws, final rounding, and validation. */
#include <datamunge/nn/midpoint_uniform.h>

#include "../check.h"

int main(void) {
  const uint32_t reference[] = {3499211612U, 581869302U, 3890346734U, 3586334585U, 545404204U, 4161255391U};
  double wide[6];
  float single[6];
  CHECK_OK(datamunge_nn_midpoint_uniform(2, 3, 5489, DATAMUNGE_NN_FLOAT64, wide));
  CHECK_OK(datamunge_nn_midpoint_uniform(3, 2, 5489, DATAMUNGE_NN_FLOAT32, single));
  for (size_t i = 0; i < 6; ++i) {
    CHECK(wide[i] == ((double)reference[i] + 0.5) / 4294967296.0);
    CHECK(wide[i] > 0 && wide[i] < 1);
    CHECK(single[i] == (float)wide[i]);
  }
  double again[6];
  CHECK_OK(datamunge_nn_midpoint_uniform(2, 3, 5489, DATAMUNGE_NN_FLOAT64, again));
  CHECK(memcmp(wide, again, sizeof wide) == 0);
  CHECK_STATUS(datamunge_nn_midpoint_uniform(0, 3, 5489, DATAMUNGE_NN_FLOAT64, wide), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_midpoint_uniform(INT64_MAX, 2, 5489, DATAMUNGE_NN_FLOAT64, wide),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_midpoint_uniform(INT64_MAX, 1, 5489, DATAMUNGE_NN_FLOAT64, wide), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_midpoint_uniform(2, 3, 5489, DATAMUNGE_NN_INT64, wide), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_midpoint_uniform(2, 3, 5489, DATAMUNGE_NN_FLOAT64, NULL), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
