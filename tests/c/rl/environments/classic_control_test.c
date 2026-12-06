/** @file classic_control_test.c
 *  @brief Verify native classic-control metadata, state, reset, cloning and physics. */
#include <datamunge/rl/environments/classic_control.h>

#include "../../check.h"

int main(void) {
  datamunge_rl_ClassicControl* owned = NULL;
  CHECK_STATUS(
      datamunge_rl_ClassicControl_create((datamunge_rl_ClassicKind)99, 1, &owned),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_rl_ClassicControl_create(DATAMUNGE_RL_CARTPOLE, -1, &owned),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(owned == NULL);

  const int         obs_widths[]    = {4, 2, 2, 3, 6};
  const int         state_widths[]  = {4, 2, 2, 2, 4};
  const int         action_counts[] = {2, 3, 1, 1, 3};
  const char* const names[]         = {
      "CartPole", "MountainCar", "MountainCarContinuous", "Pendulum", "Acrobot"};
  for (int kind = 0; kind < 5; ++kind) {
    CHECK_OK(datamunge_rl_ClassicControl_create((datamunge_rl_ClassicKind)kind, 1, &owned));
    const datamunge_rl_Env env  = datamunge_rl_ClassicControl_env(owned);
    datamunge_text         text = {0};
    CHECK_OK(datamunge_rl_Env_name(env, &text));
    CHECK(text.size == strlen(names[kind]) && memcmp(text.data, names[kind], text.size) == 0);
    int width = 0;
    CHECK_OK(datamunge_rl_Env_obs_size(env, &width));
    CHECK(width == obs_widths[kind]);
    int limit = 0;
    CHECK_OK(datamunge_rl_Env_max_steps(env, &limit));
    CHECK(limit == 1);
    datamunge_rl_ActionNames labels = {0};
    CHECK_OK(datamunge_rl_Env_action_names(env, &labels));
    CHECK(labels.size == (size_t)action_counts[kind] && labels.data[0].size > 0);
    datamunge_rl_ActionSpace space = {0};
    CHECK_OK(datamunge_rl_Env_action_space(env, &space));
    const bool continuous =
        kind == DATAMUNGE_RL_MOUNTAIN_CAR_CONTINUOUS || kind == DATAMUNGE_RL_PENDULUM;
    CHECK(
        continuous ? space.dim == 1 && space.low.size == 1 && space.high.size == 1
                   : space.n == action_counts[kind] && space.dim == 0);
    datamunge_cvec_f32 reset = {0};
    CHECK_OK(datamunge_rl_Env_reset_seeded(env, 17, &reset));
    CHECK(reset.size == (size_t)width);
    datamunge_cvec_f32 state = datamunge_rl_ClassicControl_state(owned);
    CHECK(state.size == (size_t)state_widths[kind]);
    float saved[4];
    memcpy(saved, state.data, state.size * sizeof(float));
    datamunge_rl_StepResult result = {0};
    CHECK_STATUS(
        datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 42}, &result),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK(memcmp(saved, state.data, state.size * sizeof(float)) == 0 && !result.obs.data);
    const float               input = 5.f;
    const datamunge_rl_Action action =
        continuous
            ? (datamunge_rl_Action){.discrete = -1, .continuous = datamunge_cvec_f32_of(&input, 1)}
            : (datamunge_rl_Action){.discrete = 1};
    CHECK_OK(datamunge_rl_Env_step(env, action, &result));
    CHECK(result.obs.size == (size_t)width && !result.terminated && result.truncated);
    if (kind == DATAMUNGE_RL_CARTPOLE)
      CHECK(result.reward == 1 && state.data[0] == saved[0] + .02f * saved[1]);
    if (kind == DATAMUNGE_RL_MOUNTAIN_CAR || kind == DATAMUNGE_RL_ACROBOT)
      CHECK(result.reward == -1);
    if (kind == DATAMUNGE_RL_MOUNTAIN_CAR_CONTINUOUS)
      CHECK(result.reward == -.1f);
    if (kind == DATAMUNGE_RL_PENDULUM)
      CHECK(result.reward < 0 && result.obs.data[2] == state.data[1]);
    CHECK_OK(datamunge_rl_Env_render(env, &text));
    const size_t expected_render =
        kind == DATAMUNGE_RL_CARTPOLE ? 84 : (kind == DATAMUNGE_RL_PENDULUM ? 90 : 0);
    CHECK(text.size == expected_render);
    if (text.size)
      CHECK(text.data[text.size - 1] == '\n');

    datamunge_rl_ClassicControl* clone = NULL;
    CHECK_OK(datamunge_rl_ClassicControl_clone(owned, &clone));
    const datamunge_rl_Env  copy_env = datamunge_rl_ClassicControl_env(clone);
    datamunge_rl_StepResult copy     = {0};
    CHECK_OK(datamunge_rl_Env_step(copy_env, action, &copy));
    CHECK_OK(datamunge_rl_Env_step(env, action, &result));
    CHECK(
        copy.obs.data != result.obs.data && copy.obs.size == result.obs.size &&
        memcmp(copy.obs.data, result.obs.data, copy.obs.size * sizeof(float)) == 0 &&
        copy.reward == result.reward && copy.terminated == result.terminated &&
        copy.truncated == result.truncated);
    datamunge_cvec_f32 copy_reset = {0};
    CHECK_OK(datamunge_rl_Env_reset(copy_env, &copy_reset));
    CHECK_OK(datamunge_rl_Env_reset(env, &reset));
    CHECK(
        copy_reset.size == reset.size &&
        memcmp(copy_reset.data, reset.data, reset.size * sizeof(float)) == 0);

    datamunge_rl_ClassicControl_free(clone);
    datamunge_rl_ClassicControl_free(owned);
  }

  float pos = -1.2f, vel = -.02f;
  datamunge_rl_mountain_car_integrate_impl(&pos, &vel, -.001f);
  CHECK(pos == -1.2f && vel == 0.f);
  float s[4] = {2.4f, 1.f, 0.f, 0.f};
  CHECK(datamunge_rl_cartpole_step_impl(s, 1) && s[0] > 2.4f);
  return check_finish();
}
