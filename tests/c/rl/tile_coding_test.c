/** @file tile_coding_test.c
 *  @brief Check source offsets, action blocks and tile conversion bounds. */
#include <datamunge/rl/tile_coding.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_rl_TileCoder coder;
  CHECK_OK(datamunge_rl_TileCoder_init(&coder, 2, 4, 2, 0, 1, 0, 1));
  CHECK(datamunge_rl_TileCoder_num_features(&coder) == 64);

  int64_t                 values[] = {-1, -1, -1};
  const datamunge_vec_i64 indices  = {values + 2, 2, -2};
  CHECK_OK(datamunge_rl_TileCoder_active(&coder, .2f, .2f, 1, indices));
  CHECK(values[2] == 32 && values[0] == 54 && values[1] == -1);
  CHECK_OK(datamunge_rl_TileCoder_active(&coder, -3, 4, 0, indices));
  CHECK(values[2] == 3 && values[0] == 19);

  CHECK_STATUS(
      datamunge_rl_TileCoder_active(&coder, NAN, 0, 0, indices), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite tile state and valid action required");
  CHECK_STATUS(
      datamunge_rl_TileCoder_active(&coder, FLT_MAX, 0, 0, indices), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tile coordinate exceeds integer range");
  CHECK(values[2] == 3 && values[0] == 19);
  CHECK_STATUS(
      datamunge_rl_TileCoder_init(&coder, 1024, 1024, 4, 0, 1, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tile geometry and finite increasing bounds required");
  CHECK(datamunge_rl_TileCoder_num_features(&coder) == 64);

  datamunge_rl_TileCoder bounds;
  CHECK_OK(datamunge_rl_TileCoder_init(&bounds, 1, 1, 1, 0, 1, 0, 1));
  const datamunge_vec_i64 single = datamunge_vec_i64_of(&values[1], 1);
  CHECK_OK(datamunge_rl_TileCoder_active(&bounds, -2147483520.0f, 2147483520.0f, 0, single));
  CHECK(values[1] == 0);
  CHECK_STATUS(datamunge_rl_TileCoder_active(&bounds, 2147483648.0f, 0, 0, single),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_rl_TileCoder_active(&bounds, -2147483648.0f, 0, 0, single),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
