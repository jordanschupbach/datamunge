/** @file masked_cartpole_test.c
 *  @brief Check projection, ownership and classic-control forwarding in C. */
#include <datamunge/rl/environments/classic_control.h>
#include <datamunge/rl/environments/masked_cartpole.h>

#include "../../check.h"

int main(void) {
  float source[] = {1.f, 99.f, -2.f, 99.f, 3.f, 99.f, 4.f};
  float pair[2];
  CHECK_OK(datamunge_rl_masked_cartpole_observe((datamunge_cvec_f32){source, 4, 2}, pair));
  CHECK(pair[0] == 1.f && pair[1] == 3.f);
  CHECK_OK(datamunge_rl_masked_cartpole_observe(datamunge_cvec_f32_of(source, 4), source));
  CHECK(source[0] == 1.f && source[1] == -2.f);
  CHECK_STATUS(
      datamunge_rl_masked_cartpole_observe(datamunge_cvec_f32_of(source, 3), pair),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(pair[0] == 1.f && pair[1] == 3.f);

  datamunge_rl_MaskedCartPole* cart  = NULL;
  datamunge_rl_ClassicControl* inner = NULL;
  CHECK_STATUS(datamunge_rl_MaskedCartPole_create(NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_rl_MaskedCartPole_create(&cart));
  CHECK_OK(datamunge_rl_ClassicControl_create(DATAMUNGE_RL_CARTPOLE, 500, &inner));
  const datamunge_rl_Env env  = datamunge_rl_MaskedCartPole_env(cart);
  const datamunge_rl_Env full = datamunge_rl_ClassicControl_env(inner);
  int                    count;
  CHECK_OK(datamunge_rl_Env_obs_size(env, &count));
  CHECK(count == 2);
  CHECK_OK(datamunge_rl_Env_max_steps(env, &count));
  CHECK(count == 500);
  datamunge_text name;
  CHECK_OK(datamunge_rl_Env_name(env, &name));
  CHECK(
      name.size == sizeof("MaskedCartPole") - 1 &&
      memcmp(name.data, "MaskedCartPole", name.size) == 0);
  CHECK_OK(datamunge_rl_Env_render(env, &name));
  CHECK(name.size == 0);
  datamunge_rl_ActionNames names;
  CHECK_OK(datamunge_rl_Env_action_names(env, &names));
  CHECK(names.size == 2);
  datamunge_rl_ActionSpace space;
  CHECK_OK(datamunge_rl_Env_action_space(env, &space));
  CHECK(space.kind == DATAMUNGE_RL_ACTION_DISCRETE && space.n == 2);

  datamunge_cvec_f32 masked, obs;
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 17, &masked));
  CHECK_OK(datamunge_rl_Env_reset_seeded(full, 17, &obs));
  CHECK(masked.size == 2 && masked.data[0] == obs.data[0] && masked.data[1] == obs.data[2]);
  datamunge_rl_StepResult   a, b;
  const datamunge_rl_Action move = {.discrete = 1};
  CHECK_OK(datamunge_rl_Env_step(env, move, &a));
  CHECK_OK(datamunge_rl_Env_step(full, move, &b));
  CHECK(a.obs.size == 2 && a.obs.data[0] == b.obs.data[0] && a.obs.data[1] == b.obs.data[2]);
  CHECK(a.reward == b.reward && a.terminated == b.terminated && a.truncated == b.truncated);
  const float position = a.obs.data[0];
  CHECK_STATUS(
      datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 2}, &a),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(a.obs.data[0] == position);

  datamunge_rl_MaskedCartPole* clone = NULL;
  CHECK_OK(datamunge_rl_MaskedCartPole_clone(cart, &clone));
  const datamunge_rl_Env copy = datamunge_rl_MaskedCartPole_env(clone);
  CHECK_OK(datamunge_rl_Env_step(env, move, &a));
  CHECK_OK(datamunge_rl_Env_step(copy, move, &b));
  CHECK(
      a.obs.data != b.obs.data && a.obs.data[0] == b.obs.data[0] && a.obs.data[1] == b.obs.data[1]);
  CHECK_OK(datamunge_rl_Env_reset(env, &masked));
  CHECK_OK(datamunge_rl_Env_reset(copy, &obs));
  CHECK(masked.data[0] == obs.data[0] && masked.data[1] == obs.data[1]);

  datamunge_rl_MaskedCartPole_free(clone);
  datamunge_rl_MaskedCartPole_free(cart);
  datamunge_rl_ClassicControl_free(inner);
  return check_finish();
}
