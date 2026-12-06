/** @file bootstrapped_returns_test.c
 *  @brief Verify next-state bootstrapping, trace boundaries and signed strides. */
#include <datamunge/rl/bootstrapped_returns.h>

#include "../check.h"

int main(void) {
  const float              reward[]    = {1, 2, 4};
  const float              value       = 1;
  const float              bootstrap[] = {2, 3, 5};
  const float              done[]      = {0, 1, 0};
  float                    advantage[3], target[3];
  const datamunge_cvec_f32 rewards    = datamunge_cvec_f32_of(reward, 3);
  const datamunge_cvec_f32 values     = {&value, 3, 0};
  const datamunge_cvec_f32 bootstraps = datamunge_cvec_f32_of(bootstrap, 3);
  const datamunge_cvec_f32 boundaries = datamunge_cvec_f32_of(done, 3);
  const datamunge_vec_f32  advantages = {advantage + 2, 3, -1};
  const datamunge_vec_f32  targets    = datamunge_vec_f32_of(target, 3);
  CHECK_OK(datamunge_rl_native_gae(
      rewards, values, bootstraps, boundaries, .5f, 1, advantages, targets));
  CHECK(advantage[2] == 2.25f && advantage[1] == 2.5f && advantage[0] == 5.5f);
  CHECK(target[0] == 3.25f && target[1] == 3.5f && target[2] == 6.5f);
  CHECK_STATUS(
      datamunge_rl_native_gae(rewards, values, bootstraps, boundaries, 2, 1, advantages, targets),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "native GAE shape or coefficient");
  const float              bad            = .5f;
  const datamunge_cvec_f32 bad_boundaries = {&bad, 3, 0};
  CHECK_STATUS(
      datamunge_rl_native_gae(
          rewards, values, bootstraps, bad_boundaries, .5f, 1, advantages, targets),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "native GAE nonfinite value or nonbinary boundary");
  const datamunge_cvec_f32 empty  = {0};
  const datamunge_vec_f32  output = {0};
  CHECK_OK(datamunge_rl_native_gae(empty, empty, empty, empty, 1, 1, output, output));
  return check_finish();
}
