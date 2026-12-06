/** @file normalized_mountain_car_test.c
 *  @brief Verify checked affine projection, episode flags and independent clones. */
#include <datamunge/rl/environments/classic_control.h>
#include <datamunge/rl/environments/normalized_mountain_car.h>

#include "../../check.h"

int main(void) {
  float source[] = {1.5f, 99.f, -.14f};
  float pair[2];
  CHECK_OK(datamunge_rl_normalized_mountain_car_observe((datamunge_cvec_f32){source, 2, 2}, pair));
  CHECK(pair[0] == 2.f && pair[1] == -2.f);
  source[1] = INFINITY;
  CHECK_STATUS(
      datamunge_rl_normalized_mountain_car_observe(datamunge_cvec_f32_of(source, 2), pair),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(pair[0] == 2.f && pair[1] == -2.f);
  source[1] = .07f;
  CHECK_OK(datamunge_rl_normalized_mountain_car_observe(datamunge_cvec_f32_of(source, 2), source));
  CHECK(source[0] == 2.f && source[1] == 1.f);

  datamunge_rl_NormalizedMountainCar* car   = NULL;
  datamunge_rl_ClassicControl*        inner = NULL;
  CHECK_OK(datamunge_rl_NormalizedMountainCar_create(&car));
  CHECK_OK(datamunge_rl_ClassicControl_create(DATAMUNGE_RL_MOUNTAIN_CAR, 200, &inner));
  const datamunge_rl_Env env  = datamunge_rl_NormalizedMountainCar_env(car);
  const datamunge_rl_Env full = datamunge_rl_ClassicControl_env(inner);
  int                    count;
  CHECK_OK(datamunge_rl_Env_obs_size(env, &count));
  CHECK(count == 2);
  CHECK_OK(datamunge_rl_Env_max_steps(env, &count));
  CHECK(count == 200);
  datamunge_text name;
  CHECK_OK(datamunge_rl_Env_name(env, &name));
  CHECK(
      name.size == sizeof("NormalizedMountainCar") - 1 &&
      memcmp(name.data, "NormalizedMountainCar", name.size) == 0);
  datamunge_rl_ActionSpace space;
  CHECK_OK(datamunge_rl_Env_action_space(env, &space));
  CHECK(space.kind == DATAMUNGE_RL_ACTION_DISCRETE && space.n == 3);
  datamunge_rl_ActionNames names;
  CHECK_OK(datamunge_rl_Env_action_names(env, &names));
  CHECK(names.size == 3);

  datamunge_cvec_f32 mapped, obs;
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 17, &mapped));
  CHECK_OK(datamunge_rl_Env_reset_seeded(full, 17, &obs));
  CHECK(mapped.size == 2 && mapped.data[0] == (obs.data[0] + .3f) / .9f && mapped.data[1] == 0.f);
  const datamunge_rl_Action coast = {.discrete = 1};
  for (int i = 0; i < 200; ++i) {
    datamunge_rl_StepResult a, b;
    CHECK_OK(datamunge_rl_Env_step(env, coast, &a));
    CHECK_OK(datamunge_rl_Env_step(full, coast, &b));
    CHECK(a.obs.data[0] == (b.obs.data[0] + .3f) / .9f && a.obs.data[1] == b.obs.data[1] / .07f);
    CHECK(a.reward == b.reward && !a.terminated && a.truncated == (i == 199));
  }

  datamunge_rl_NormalizedMountainCar* clone = NULL;
  CHECK_OK(datamunge_rl_NormalizedMountainCar_clone(car, &clone));
  const datamunge_rl_Env copy = datamunge_rl_NormalizedMountainCar_env(clone);
  CHECK_OK(datamunge_rl_Env_reset(env, &mapped));
  CHECK_OK(datamunge_rl_Env_reset(copy, &obs));
  CHECK(mapped.data != obs.data && mapped.data[0] == obs.data[0] && mapped.data[1] == obs.data[1]);

  datamunge_rl_NormalizedMountainCar_free(clone);
  datamunge_rl_NormalizedMountainCar_free(car);
  datamunge_rl_ClassicControl_free(inner);
  return check_finish();
}
