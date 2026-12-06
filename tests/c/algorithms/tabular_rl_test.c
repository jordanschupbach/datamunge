/** @file tabular_rl_test.c
 *  @brief Verify the native control methods and their different behavior draw order. */
#include <datamunge/algorithms/tabular_rl.h>

#include "../check.h"

typedef struct {
  size_t draws, selections, updates;
} Calls;

static datamunge_status unit(void* user, double* out) {
  ++((Calls*)user)->draws;
  *out = 0;
  return DATAMUNGE_OK;
}

static datamunge_status right(void* user, size_t count, size_t* out) {
  (void)user;
  CHECK(count == 2);
  *out = 1;
  return DATAMUNGE_OK;
}

static datamunge_status selection(void* user, const datamunge_algorithms_TabularAction* action) {
  Calls* calls = user;
  CHECK(action->action == 1 && action->explored);
  ++calls->selections;
  return DATAMUNGE_OK;
}

static datamunge_status update(void* user, const datamunge_algorithms_TabularUpdate* step) {
  Calls* calls = user;
  CHECK(step->choice.action == 1 && step->choice.draw == 0 && step->step.reward == -1);
  CHECK(step->episode_return == -1.0 - calls->updates);
  ++calls->updates;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_TabularFixture fixture = {0};
  CHECK_OK(datamunge_algorithms_tabular_fixture(DATAMUNGE_TABULAR_CORRIDOR, 1, 3, -1, 0, &fixture));
  const datamunge_algorithms_TabularEnvironment env = datamunge_algorithms_tabular_fixture_environment(&fixture);
  datamunge_algorithms_RLParameters p = {0.5, 0.9, 1.0, 1, 1, 0};
  datamunge_algorithms_TabularLimits limits = {0};
  Calls calls = {0};
  const datamunge_algorithms_TabularDraws draws = {unit, right, &calls};
  const datamunge_algorithms_TabularObserver observer = {NULL, selection, update, &calls};
  datamunge_algorithms_TabularRun run = {0};

  CHECK_OK(datamunge_algorithms_q_learning_run(env, p, limits, &draws, &observer, &run));
  CHECK(calls.draws == 1 && calls.updates == 1 && calls.selections == 0);
  CHECK(run.action_selections == 1 && run.q[1] == -0.5 && run.greedy_policy[0] == 0);
  datamunge_algorithms_TabularRun_free(&run);

  calls = (Calls){0};
  CHECK_OK(datamunge_algorithms_sarsa_run(env, p, limits, &draws, &observer, &run));
  CHECK(calls.selections == 2 && calls.draws == 2 && calls.updates == 1);
  CHECK(run.episode_steps[0] == 1 && !run.terminated[0] && run.episode_returns[0] == -1);
  datamunge_algorithms_TabularRun_free(&run);
  limits.max_trace_entries = 8;
  calls = (Calls){0};
  CHECK_STATUS(datamunge_algorithms_sarsa_run(env, p, limits, &draws, &observer, &run),
               DATAMUNGE_LENGTH_ERROR);
  CHECK(calls.draws == 1 && calls.updates == 0);
  CHECK_STR(datamunge_last_error(), "SARSA: capture policy");

  const size_t policy[] = {1, 1, 0};
  double total = 0;
  bool terminal = false;
  CHECK_OK(datamunge_algorithms_tabular_policy_rollout(env, policy, 3, 2, 7, NULL, NULL, &total, &terminal));
  CHECK(terminal && total == -2);
  double means[3];
  CHECK_OK(datamunge_algorithms_trailing_return_mean((double[]){1, 3, 8}, 3, 2, means));
  CHECK(means[0] == 1 && means[1] == 2 && means[2] == 5.5);
  return check_finish();
}
