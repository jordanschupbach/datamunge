/** @file atari_frames_test.c
 *  @brief Verify byte preprocessing, chronological eviction and the owning native stack. */
#include <datamunge/rl/environments/atari_frames.h>
#include <string.h>

#include "../../check.h"

int main(void) {
  enum { side = DATAMUNGE_RL_ATARI_FRAME_SIDE, pixels = DATAMUNGE_RL_ATARI_FRAME_PIXELS };
  uint8_t                 current[]   = {1, 4, 8, 2};
  const uint8_t           previous[]  = {3, 7, 2, 6};
  const datamunge_vec_u8  pool_target = {current, 2, 2};
  const datamunge_cvec_u8 pool_source = {previous + 3, 2, -2};
  CHECK_OK(datamunge_rl_atari_frame_max_pool(pool_target, pool_source));
  CHECK(current[0] == 6 && current[1] == 4 && current[2] == 8 && current[3] == 2);
  CHECK_STATUS(
      datamunge_rl_atari_frame_max_pool(pool_target, datamunge_cvec_u8_of(previous, 4)),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(current[0] == 6 && current[2] == 8);
  CHECK_OK(datamunge_rl_atari_frame_max_pool(pool_target, datamunge_cvec_u8_of(NULL, 0)));

  const uint8_t           gray[]  = {255, 128, 64, 0};
  const datamunge_cvec_u8 flipped = {gray + 3, 4, -1};
  uint8_t                 resized[pixels];
  CHECK_OK(datamunge_rl_atari_frame_resize(flipped, 2, 2, datamunge_vec_u8_of(resized, pixels)));
  CHECK(
      resized[0] == 0 && resized[side - 1] == 64 && resized[side * (side - 1)] == 128 &&
      resized[pixels - 1] == 255);
  const datamunge_vec_u8 backwards = {resized + pixels - 1, pixels, -1};
  CHECK_OK(datamunge_rl_atari_frame_resize(flipped, 2, 2, backwards));
  CHECK(resized[0] == 255 && resized[pixels - 1] == 0);
  CHECK_STATUS(
      datamunge_rl_atari_frame_resize(flipped, INT32_MAX, INT32_MAX, backwards),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(resized[0] == 255 && resized[pixels - 1] == 0);

  float                   normalized[pixels];
  const datamunge_vec_f32 reverse_obs = {normalized + pixels - 1, pixels, -1};
  CHECK_OK(datamunge_rl_atari_frame_normalize(datamunge_cvec_u8_of(resized, pixels), reverse_obs));
  CHECK(normalized[0] == 0 && normalized[pixels - 1] == 1);

  datamunge_rl_AtariFrameStack stack;
  CHECK_OK(datamunge_rl_AtariFrameStack_init(&stack, 1, 1));
  datamunge_cvec_u8 last = {0};
  CHECK_STATUS(datamunge_rl_AtariFrameStack_last(&stack, &last), DATAMUNGE_LOGIC_ERROR);
  CHECK(last.data == NULL);
  float observation[4 * pixels];
  observation[0]              = -1;
  const datamunge_vec_f32 obs = datamunge_vec_f32_of(observation, 4 * pixels);
  CHECK_STATUS(datamunge_rl_AtariFrameStack_observe(&stack, obs), DATAMUNGE_LOGIC_ERROR);
  CHECK(observation[0] == -1);

  for (uint8_t i = 0; i < 7; ++i) {
    CHECK_OK(datamunge_rl_AtariFrameStack_push(&stack, datamunge_cvec_u8_of(&i, 1)));
    CHECK_OK(datamunge_rl_AtariFrameStack_last(&stack, &last));
    CHECK(last.size == pixels && last.data[pixels - 1] == i);
  }
  CHECK_OK(datamunge_rl_AtariFrameStack_observe(&stack, obs));
  for (size_t i = 0; i < 4; ++i)
    CHECK(
        observation[i * pixels] == (i + 3) / 255.f &&
        observation[(i + 1) * pixels - 1] == (i + 3) / 255.f);
  CHECK_STATUS(datamunge_rl_AtariFrameStack_push(&stack, flipped), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_rl_AtariFrameStack_init(&stack, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_rl_AtariFrameStack_last(&stack, &last));
  CHECK(last.data[0] == 6);
  datamunge_rl_AtariFrameStack independent = stack;
  datamunge_rl_AtariFrameStack_clear(&stack);
  CHECK_STATUS(datamunge_rl_AtariFrameStack_observe(&stack, obs), DATAMUNGE_LOGIC_ERROR);
  CHECK_OK(datamunge_rl_AtariFrameStack_observe(&independent, obs));
  CHECK(observation[0] == 3 / 255.f);
  return check_finish();
}
