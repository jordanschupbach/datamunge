/** @file bandit_test.c
 *  @brief Check native stationary and contextual bandit semantics. */
#include <datamunge/rl/environments/bandit.h>
#include <string.h>

#include "../../check.h"

static bool reward_is(datamunge_rl_Env env, int arm, float reward) {
  datamunge_rl_StepResult result;
  return datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = arm}, &result) ==
             DATAMUNGE_OK &&
         result.reward == reward && result.terminated && !result.truncated && result.obs.size == 0;
}

static void stationary(void) {
  float                parameters[] = {0.f, -1.f, 1.f, -1.f, 1.f};
  datamunge_cvec_f32   input        = {parameters, 3, 2};
  datamunge_rl_Bandit* bandit       = NULL;
  CHECK_STATUS(
      datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_CONTEXTUAL, input, 0, &bandit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_GAUSSIAN, input, -.25f, &bandit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_BERNOULLI, input, 1, &bandit),
      DATAMUNGE_INVALID_ARGUMENT);
  parameters[2] = INFINITY;
  CHECK_STATUS(
      datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_GAUSSIAN, input, 0, &bandit),
      DATAMUNGE_INVALID_ARGUMENT);
  parameters[2] = 1.001f;
  CHECK_STATUS(
      datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_BERNOULLI, input, 0, &bandit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(bandit == NULL);
  parameters[2] = 1.f;
  CHECK_OK(datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_BERNOULLI, input, 0, &bandit));
  const datamunge_rl_Env env = datamunge_rl_Bandit_env(bandit);
  parameters[2]              = .1f;
  int best                   = -1;
  CHECK_OK(datamunge_rl_Bandit_best_arm(bandit, &best));
  CHECK(best == 1);
  float mean;
  CHECK_OK(datamunge_rl_Bandit_expected_reward(bandit, 1, &mean));
  CHECK(mean == 1.f);
  CHECK_STATUS(datamunge_rl_Bandit_expected_reward(bandit, 3, &mean), DATAMUNGE_OUT_OF_RANGE);
  CHECK(mean == 1.f);

  datamunge_cvec_f32 observation;
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 17, &observation));
  CHECK(observation.size == 0);
  CHECK(datamunge_rl_Bandit_context(bandit).size == 0);
  CHECK(reward_is(env, 0, 0));
  CHECK(reward_is(env, 1, 1));

  datamunge_text name;
  CHECK_OK(datamunge_rl_Env_name(env, &name));
  CHECK(
      name.size == sizeof "BernoulliBandit(3)" - 1 &&
      memcmp(name.data, "BernoulliBandit(3)", name.size) == 0);
  datamunge_rl_ActionNames labels, again;
  CHECK_OK(datamunge_rl_Env_action_names(env, &labels));
  CHECK(
      labels.size == 3 && labels.data[2].size == 5 && memcmp(labels.data[2].data, "arm 2", 5) == 0);
  CHECK_OK(datamunge_rl_Env_action_names(env, &again));
  CHECK(labels.data == again.data);
  datamunge_rl_ActionSpace space;
  CHECK_OK(datamunge_rl_Env_action_space(env, &space));
  CHECK(space.kind == DATAMUNGE_RL_ACTION_DISCRETE && space.n == 3);
  datamunge_rl_Bandit_free(bandit);

  CHECK_OK(datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_GAUSSIAN, input, -0.f, &bandit));
  CHECK(reward_is(datamunge_rl_Bandit_env(bandit), 1, .1f));
  datamunge_rl_Bandit_free(bandit);

  datamunge_rl_Bandit *first, *copy;
  CHECK_OK(datamunge_rl_Bandit_testbed(7, 199, &first));
  CHECK_OK(datamunge_rl_Bandit_clone(first, &copy));
  const datamunge_rl_Env a = datamunge_rl_Bandit_env(first), b = datamunge_rl_Bandit_env(copy);
  for (int pull = 0; pull < 24; ++pull) {
    datamunge_rl_StepResult   x, y;
    const datamunge_rl_Action action = {.discrete = pull % 7};
    CHECK_OK(datamunge_rl_Env_step(a, action, &x));
    CHECK_OK(datamunge_rl_Env_step(b, action, &y));
    CHECK(x.reward == y.reward && x.terminated && !x.truncated);
  }
  datamunge_rl_Bandit_free(first);
  datamunge_rl_Bandit_free(copy);
}

static void contextual(void) {
  datamunge_rl_Bandit* bandit = NULL;
  CHECK_STATUS(datamunge_rl_Bandit_contextual(4097, 1, 0, &bandit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_rl_Bandit_contextual(3, 4, 19, &bandit));
  const datamunge_rl_Env env = datamunge_rl_Bandit_env(bandit);
  CHECK(datamunge_rl_Bandit_context(bandit).size == 0);
  int result;
  CHECK_OK(datamunge_rl_Env_obs_size(env, &result));
  CHECK(result == 3);
  CHECK_STATUS(datamunge_rl_Bandit_best_arm(bandit, &result), DATAMUNGE_LOGIC_ERROR);
  float reward;
  CHECK_STATUS(datamunge_rl_Bandit_expected_reward(bandit, 1, &reward), DATAMUNGE_LOGIC_ERROR);
  datamunge_rl_StepResult transition = {0};
  CHECK_STATUS(
      datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 1}, &transition),
      DATAMUNGE_LOGIC_ERROR);
  CHECK_STATUS(
      datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 4}, &transition),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_cvec_f32 row;
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 49, &row));
  CHECK(row.size == 3 && row.stride == 1);
  CHECK(datamunge_rl_Bandit_context(bandit).data == row.data);
  const float old[] = {row.data[0], row.data[1], row.data[2]};
  CHECK_OK(datamunge_rl_Bandit_best_arm(bandit, &result));
  CHECK_OK(datamunge_rl_Bandit_expected_reward(bandit, result, &reward));
  CHECK(reward >= 0.f && reward <= 1.f);
  for (int arm = 0; arm < 4; ++arm) {
    float arm_reward;
    CHECK_OK(datamunge_rl_Bandit_expected_reward(bandit, arm, &arm_reward));
    CHECK(arm_reward <= reward);
  }

  datamunge_rl_Bandit* copy;
  CHECK_OK(datamunge_rl_Bandit_clone(bandit, &copy));
  const datamunge_rl_Env   copy_env = datamunge_rl_Bandit_env(copy);
  const datamunge_cvec_f32 copied   = datamunge_rl_Bandit_context(copy);
  CHECK(
      copied.size == row.size && copied.data != row.data &&
      memcmp(old, copied.data, sizeof old) == 0);
  float other;
  CHECK_OK(datamunge_rl_Bandit_expected_reward(copy, result, &other));
  CHECK(other == reward);
  datamunge_rl_StepResult   copy_transition;
  const datamunge_rl_Action action = {.discrete = result};
  CHECK_OK(datamunge_rl_Env_step(env, action, &transition));
  CHECK_OK(datamunge_rl_Env_step(copy_env, action, &copy_transition));
  CHECK(
      transition.reward == copy_transition.reward && transition.terminated &&
      transition.obs.size == 0);
  CHECK(memcmp(old, row.data, sizeof old) == 0);
  datamunge_cvec_f32 copy_row;
  CHECK_OK(datamunge_rl_Env_reset(env, &row));
  CHECK_OK(datamunge_rl_Env_reset(copy_env, &copy_row));
  CHECK(copy_row.data != row.data && memcmp(row.data, copy_row.data, sizeof old) == 0);

  datamunge_rl_Bandit_free(copy);
  datamunge_rl_Bandit_free(bandit);
  CHECK_OK(datamunge_rl_Bandit_contextual(1, 1, 2, &bandit));
  CHECK_OK(datamunge_rl_Bandit_best_arm(bandit, &result));
  CHECK(result == 0);
  datamunge_rl_Bandit_free(bandit);
}

int main(void) {
  stationary();
  contextual();
  return check_finish();
}
