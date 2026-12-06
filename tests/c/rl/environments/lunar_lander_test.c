/** @file lunar_lander_test.c
 *  @brief Verify native lunar reset, dynamics, touchdown flags and metadata. */
#include <datamunge/rl/environments/lunar_lander.h>

#include "../../check.h"

int main(void) {
  datamunge_rl_LunarLander* lander = NULL;
  CHECK_STATUS(datamunge_rl_LunarLander_create(-1, &lander), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!lander);
  CHECK_OK(datamunge_rl_LunarLander_create(1, &lander));
  const datamunge_rl_Env env   = datamunge_rl_LunarLander_env(lander);
  datamunge_cvec_f32     reset = {0};
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 3, &reset));
  CHECK(reset.size == 8 && reset.data[1] == 1.4f && reset.data[5] == 0.f);
  CHECK(reset.data[6] == 0.f && reset.data[7] == 0.f);
  datamunge_rl_LunarLanderState before = {0}, after = {0};
  int                           action = -1;
  CHECK_OK(datamunge_rl_LunarLander_state(lander, &before, &action));
  CHECK(action == 0 && !before.landed && !before.crashed);
  datamunge_rl_StepResult result = {0};
  CHECK_STATUS(
      datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 4}, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_rl_LunarLander_state(lander, &after, &action));
  CHECK(action == 0 && before.x == after.x && before.vy == after.vy);
  CHECK_OK(datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 0}, &result));
  const float vy = before.vy - 1.6f * .02f;
  CHECK(result.obs.data[3] == vy && result.obs.data[1] == before.y + vy * .02f);
  CHECK(!result.terminated && result.truncated);
  CHECK_OK(datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 2}, &result));
  CHECK_OK(datamunge_rl_LunarLander_state(lander, &after, &action));
  CHECK(action == 2 && after.y == result.obs.data[1]);
  datamunge_rl_LunarLander* copy = NULL;
  CHECK_OK(datamunge_rl_LunarLander_clone(lander, &copy));
  const datamunge_rl_Env  copy_env = datamunge_rl_LunarLander_env(copy);
  datamunge_rl_StepResult same     = {0};
  CHECK_OK(datamunge_rl_Env_step(copy_env, (datamunge_rl_Action){.discrete = 1}, &same));
  CHECK(after.y == result.obs.data[1]);
  CHECK_OK(datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 1}, &result));
  CHECK(
      same.obs.size == result.obs.size && same.obs.data != result.obs.data &&
      memcmp(same.obs.data, result.obs.data, result.obs.size * sizeof(float)) == 0 &&
      same.reward == result.reward && same.truncated == result.truncated);
  datamunge_cvec_f32 a = {0}, b = {0};
  CHECK_OK(datamunge_rl_Env_reset(copy_env, &a));
  CHECK_OK(datamunge_rl_Env_reset(env, &b));
  CHECK(a.size == b.size && memcmp(a.data, b.data, a.size * sizeof(float)) == 0);
  datamunge_rl_LunarLander_free(copy);
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 3, &reset));
  CHECK(reset.data[0] == before.x && reset.data[3] == before.vy && reset.data[4] == before.angle);

  datamunge_rl_ActionNames names = {0};
  CHECK_OK(datamunge_rl_Env_action_names(env, &names));
  CHECK(
      names.size == 4 && names.data[2].size == 11 &&
      memcmp(names.data[2].data, "main engine", 11) == 0);
  datamunge_text render = {0};
  CHECK_OK(datamunge_rl_Env_render(env, &render));
  CHECK(render.size == 242 && render.data[21] == '\n');
  CHECK(memcmp(render.data + 10 * 22 + 8, "=====", 5) == 0);
  datamunge_rl_LunarLander_free(lander);

  datamunge_rl_LunarLanderState   gentle   = {.y = .001f, .vy = -.1f};
  float                           previous = 0;
  const datamunge_rl_LunarOutcome landed   = datamunge_rl_lunar_step_impl(&gentle, 0, &previous);
  CHECK(landed.terminated && landed.reward == 100.f && gentle.landed && !gentle.crashed);
  CHECK(gentle.y == 0 && gentle.vy == 0);
  datamunge_rl_LunarLanderState rough     = {.x = .5f, .y = .001f, .vx = .9f, .vy = -.3f};
  previous                                = 0;
  const datamunge_rl_LunarOutcome crashed = datamunge_rl_lunar_step_impl(&rough, 0, &previous);
  CHECK(crashed.terminated && !rough.landed && rough.crashed && crashed.reward < -100.f);
  float observation[8];
  datamunge_rl_lunar_observe_impl(&rough, observation);
  CHECK(rough.vx == 0 && rough.vy == 0 && observation[6] == 1 && observation[7] == 1);
  return check_finish();
}
