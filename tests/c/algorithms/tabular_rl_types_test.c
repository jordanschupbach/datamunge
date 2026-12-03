/* C tests for datamunge/algorithms/tabular_rl_types.h */
#include <datamunge/algorithms/tabular_rl_types.h>

#include "../check.h"

static datamunge_status reset(size_t* state, void* user) {
  (void)user;
  *state = 0;
  return DATAMUNGE_OK;
}

static datamunge_status step(size_t state, size_t action, datamunge_algorithms_StepResult* out, void* user) {
  int* calls = (int*)user;
  ++*calls;
  out->next_state = state + action;
  out->reward = 1.0;
  out->terminal = out->next_state >= 2;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_RLParameters p = datamunge_algorithms_RLParameters_default();
  CHECK(p.learning_rate == 0.1 && p.discount == 0.99 && p.epsilon == 0.1);
  CHECK(p.episodes == 500 && p.max_steps == 1000 && p.seed == 0);
  int calls = 0;
  datamunge_algorithms_TabularEnvironment env = {3, 2, reset, step, &calls};
  size_t s = 9;
  datamunge_algorithms_StepResult r;
  CHECK_OK(env.reset(&s, env.user));
  CHECK(s == 0);
  CHECK_OK(env.step(s, 1, &r, env.user));
  CHECK(r.next_state == 1 && !r.terminal && calls == 1);
  CHECK_OK(env.step(r.next_state, 1, &r, env.user));
  CHECK(r.terminal && r.reward == 1.0 && calls == 2);
  return check_finish();
}
