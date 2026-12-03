/* C tests for datamunge/algorithms/td_prediction.h. */
#include <datamunge/algorithms/td_prediction.h>

#include <math.h>

#include "../check.h"

/* Two states: 0 -> 1 (reward 1), 1 -> terminal (reward 2). */
static datamunge_status chain_reset(size_t* state, void* user) {
  (void)user;
  *state = 0;
  return DATAMUNGE_OK;
}

static datamunge_status chain_step(size_t s, size_t a, datamunge_algorithms_StepResult* out, void* user) {
  (void)a;
  (void)user;
  out->next_state = 1;
  out->reward = s == 0 ? 1 : 2;
  out->terminal = s == 1;
  return DATAMUNGE_OK;
}

static datamunge_status bad_reset(size_t* state, void* user) {
  (void)user;
  *state = 5;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_algorithms_TabularEnvironment env = {2, 1, chain_reset, chain_step, NULL};
  const size_t policy[2] = {0, 0};
  datamunge_algorithms_RLParameters p = datamunge_algorithms_RLParameters_default();
  p.learning_rate = 0.5;
  p.discount = 1;
  p.episodes = 2;
  const datamunge_algorithms_TDPredictionOptions o = {1000000, 1000000, 20000000, 1000000};
  datamunge_algorithms_TDPredictionRun r;
  CHECK_OK(datamunge_algorithms_td_prediction_run(&env, policy, 2, p, o, &r));
  /* Episode 1: V0 = 0.5, V1 = 1. Episode 2: V0 = 0.5 + 0.5 (1 + 1 - 0.5) = 1.25, V1 = 1.5. */
  CHECK(r.value[0] == 1.25 && r.value[1] == 1.5);
  CHECK(r.episode_count == 2 && r.episode_returns[1] == 3 && r.resets == 2 && r.transitions == 4);
  CHECK(r.terminated == 2 && r.truncated == 0 && r.steps == NULL);
  datamunge_algorithms_TDPredictionRun_free(&r);

  CHECK_OK(datamunge_algorithms_td_prediction_trace(&env, policy, 2, p, o, &r));
  CHECK(r.step_count == 4 && r.steps[2].before == 0.5 && r.steps[2].successor == 1 && r.steps[2].target == 2);
  CHECK(r.steps[3].terminal && r.steps[3].successor == 0 && r.steps[3].after == 1.5);
  CHECK(r.snapshot_count == 3 && r.episodes[0].episode == 0 && r.episode_values[0] == 0);
  CHECK(r.episodes[1].transitions == 2 && r.episodes[1].terminated && r.episode_values[2] == 0.5);
  datamunge_algorithms_TDPredictionRun_free(&r);

  datamunge_algorithms_TDPredictionOptions tight = o;
  tight.max_history_values = 4;
  CHECK_STATUS(datamunge_algorithms_td_prediction_trace(&env, policy, 2, p, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "TD history");
  tight = o;
  tight.max_transitions = 3;
  CHECK_STATUS(datamunge_algorithms_td_prediction_run(&env, policy, 2, p, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "TD transitions");
  p.max_steps = 1;
  CHECK_OK(datamunge_algorithms_td_prediction_run(&env, policy, 2, p, o, &r));
  CHECK(r.truncated == 2 && r.terminated == 0);
  datamunge_algorithms_TDPredictionRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_td_prediction_run(&env, policy, 1, p, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TD geometry/controls");
  const size_t bad_policy[2] = {0, 1};
  CHECK_STATUS(datamunge_algorithms_td_prediction_run(&env, bad_policy, 2, p, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TD policy action");
  const datamunge_algorithms_TabularEnvironment bad = {2, 1, bad_reset, chain_step, NULL};
  CHECK_STATUS(datamunge_algorithms_td_prediction_run(&bad, policy, 2, p, o, &r), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "TD reset state");

  /* Random walk: values approach the truth. */
  datamunge_algorithms_TDRandomWalk walk;
  datamunge_algorithms_TDRandomWalk_init(&walk, 2024);
  const datamunge_algorithms_TabularEnvironment rw = datamunge_algorithms_td_random_walk_environment(&walk);
  size_t wp[7] = {0};
  datamunge_algorithms_RLParameters q = datamunge_algorithms_RLParameters_default();
  q.learning_rate = 0.05;
  q.discount = 1;
  q.episodes = 300;
  CHECK_OK(datamunge_algorithms_td_prediction_run(&rw, wp, 7, q, o, &r));
  double rmse = 0;
  CHECK_OK(datamunge_algorithms_td_random_walk_rmse(r.value, 7, &rmse));
  CHECK(rmse < 0.2 && r.value[0] == 0 && r.value[6] == 0);
  datamunge_algorithms_TDPredictionRun_free(&r);
  datamunge_algorithms_StepResult sr;
  CHECK_STATUS(rw.step(0, 0, &sr, rw.user), DATAMUNGE_OUT_OF_RANGE);
  double truth[7];
  datamunge_algorithms_td_random_walk_truth(truth);
  CHECK(truth[3] == 0.5 && truth[6] == 0);
  CHECK_OK(datamunge_algorithms_td_random_walk_rmse(truth, 7, &rmse));
  CHECK(rmse == 0);
  CHECK_STATUS(datamunge_algorithms_td_random_walk_rmse(truth, 6, &rmse), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
