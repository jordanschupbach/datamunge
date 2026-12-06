/** @file corridor_test.c
 *  @brief Verify the native corridor's seed, guards, rewards and vector integration. */
#include <datamunge/rl/environments/corridor.h>
#include <datamunge/rl/environments/vector.h>

#include "../../check.h"

typedef struct Batch {
  datamunge_rl_Corridor* corridors[2];
  float                  final[2];
  float                  initial[2];
  float                  reward[2];
  bool                   terminal[2];
} Batch;

static datamunge_status factory(void* user, int row, datamunge_rl_Env* env) {
  Batch* batch = user;
  *env         = datamunge_rl_Corridor_env(batch->corridors[row]);
  return DATAMUNGE_OK;
}

static datamunge_status observe(void* user, int row, datamunge_cvec_f32 values) {
  Batch* batch = user;
  if (values.size != 1)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "expected one observation");
  batch->initial[row] = values.data[0];
  return DATAMUNGE_OK;
}

static datamunge_status collect(void* user, int row, const datamunge_rl_StepResult* step) {
  Batch* batch = user;
  if (step->obs.size != 1 || step->truncated)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unexpected corridor result");
  batch->final[row]    = step->obs.data[0];
  batch->reward[row]   = step->reward;
  batch->terminal[row] = step->terminated;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_rl_Corridor* corridor = NULL;
  CHECK_STATUS(datamunge_rl_Corridor_create(2, 20, &corridor), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "corridor length3..1000000 required");
  CHECK(!corridor);
  CHECK_STATUS(datamunge_rl_Corridor_create(2, -1, &corridor), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonnegative time limit required");
  CHECK_OK(datamunge_rl_Corridor_create(3, 20, &corridor));
  const datamunge_rl_Env env    = datamunge_rl_Corridor_env(corridor);
  datamunge_text         render = {0};
  CHECK_OK(datamunge_rl_Env_render(env, &render));
  CHECK(render.size == 3 && memcmp(render.data, "A.G", 3) == 0);
  datamunge_rl_StepResult   result = {0};
  const datamunge_rl_Action right = {.discrete = 1}, wrong = {.discrete = 2};
  CHECK_STATUS(datamunge_rl_Env_step(env, wrong, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete action outside space");
  CHECK_STATUS(datamunge_rl_Env_step(env, right, &result), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "reset corridor after termination");
  datamunge_cvec_f32 start = {0};
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 1, &start));
  CHECK(start.size == 1 && start.data[0] == 1);
  CHECK_OK(datamunge_rl_Env_step(env, right, &result));
  CHECK(result.obs.data[0] == 2 && result.reward == 1 && result.terminated && !result.truncated);
  CHECK_STATUS(datamunge_rl_Env_step(env, right, &result), DATAMUNGE_LOGIC_ERROR);
  CHECK_OK(datamunge_rl_Env_render(env, &render));
  CHECK(render.size == 3 && memcmp(render.data, "x.A", 3) == 0);
  datamunge_rl_Corridor_free(corridor);

  CHECK_OK(datamunge_rl_Corridor_create(7, 1, &corridor));
  const datamunge_rl_Env limited = datamunge_rl_Corridor_env(corridor);
  CHECK_OK(datamunge_rl_Env_reset_seeded(limited, 1, &start));
  CHECK(start.data[0] == 3);
  CHECK_OK(datamunge_rl_Env_step(limited, right, &result));
  CHECK(result.obs.data[0] == 4 && result.reward == 0 && !result.terminated && result.truncated);
  datamunge_rl_Corridor* copy = NULL;
  CHECK_OK(datamunge_rl_Env_render(limited, &render));
  CHECK_OK(datamunge_rl_Corridor_clone(corridor, &copy));
  const datamunge_rl_Env  copy_env = datamunge_rl_Corridor_env(copy);
  datamunge_rl_StepResult same     = {0};
  CHECK_OK(datamunge_rl_Env_step(copy_env, right, &same));
  CHECK(result.obs.data[0] == 4);
  CHECK_OK(datamunge_rl_Env_step(limited, right, &result));
  CHECK(
      same.obs.data[0] == result.obs.data[0] && same.reward == result.reward &&
      same.terminated == result.terminated && same.truncated == result.truncated);
  datamunge_rl_Corridor_free(copy);
  datamunge_rl_Corridor_free(corridor);

  Batch batch = {0};
  for (int row = 0; row < 2; ++row)
    CHECK_OK(datamunge_rl_Corridor_create(3, 20, &batch.corridors[row]));
  datamunge_rl_VecEnv* vector = NULL;
  CHECK_OK(datamunge_rl_VecEnv_create(factory, &batch, 2, 1, 2, &vector));
  const datamunge_rl_VecSinks sinks = {.user = &batch, .observe = observe, .step = collect};
  CHECK_OK(datamunge_rl_VecEnv_reset(vector, &sinks, NULL));
  CHECK(batch.initial[0] == 1 && batch.initial[1] == 1);
  const datamunge_rl_Action actions[] = {right, right};
  CHECK_OK(datamunge_rl_VecEnv_step(vector, actions, 2, &sinks, NULL));
  CHECK(batch.final[0] == 2 && batch.final[1] == 0);
  CHECK(batch.reward[0] == 1 && batch.reward[1] == -1);
  CHECK(batch.terminal[0] && batch.terminal[1] && batch.initial[0] == 1 && batch.initial[1] == 1);
  datamunge_rl_VecEnv_free(vector);
  for (int row = 0; row < 2; ++row)
    datamunge_rl_Corridor_free(batch.corridors[row]);
  return check_finish();
}
