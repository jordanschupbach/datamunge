/** @file interface_test.c
 *  @brief Verify the native environment action contract, dispatch and episode limits. */
#include <datamunge/rl/environments/interface.h>

#include "../../check.h"

typedef struct Engine {
  uint64_t next;
  unsigned draws;
} Engine;

static uint64_t draw_raw(void* user) {
  Engine* rng = user;
  ++rng->draws;
  return rng->next++;
}

static float draw_uniform(void* user, float low, float high) {
  Engine* rng = user;
  ++rng->draws;
  return low + (high - low) * .25f;
}

typedef struct Simulation {
  float state;
  int   calls;
  bool  fail_seed;
  bool  fail_reset;
} Simulation;

static datamunge_status seed(void* self, uint64_t value) {
  Simulation* sim = self;
  sim->calls      = sim->calls * 10 + 1;
  if (sim->fail_seed)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "seed rejected");
  sim->state = (float)(value % 11);
  return DATAMUNGE_OK;
}

static datamunge_status reset(void* self, datamunge_cvec_f32* obs) {
  Simulation* sim = self;
  sim->calls      = sim->calls * 10 + 2;
  *obs            = datamunge_cvec_f32_of(&sim->state, 1);
  if (sim->fail_reset)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "reset rejected");
  return DATAMUNGE_OK;
}

static datamunge_status step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  Simulation*                    sim   = self;
  const datamunge_rl_ActionSpace space = {.kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = 2};
  *out                                 = (datamunge_rl_StepResult){0};
  DATAMUNGE_TRY(datamunge_rl_env_validate_action(space, action));
  sim->state += (float)action.discrete;
  *out =
      (datamunge_rl_StepResult){datamunge_cvec_f32_of(&sim->state, 1), -2, false, sim->state >= 5};
  return DATAMUNGE_OK;
}

static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* value) {
  (void)self;
  *value = (datamunge_rl_ActionSpace){.kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = 2};
  return DATAMUNGE_OK;
}

static datamunge_status observation_width(const void* self, int* value) {
  (void)self;
  *value = 1;
  return DATAMUNGE_OK;
}

static datamunge_status max_steps(const void* self, int* value) {
  (void)self;
  *value = 5;
  return DATAMUNGE_OK;
}

static datamunge_status name(const void* self, datamunge_text* value) {
  (void)self;
  *value = datamunge_text_of("grid");
  return DATAMUNGE_OK;
}

static datamunge_status action_names(const void* self, datamunge_rl_ActionNames* value) {
  (void)self;
  static const datamunge_text names[] = {{"wait", 4}, {"advance", 7}};
  *value                              = (datamunge_rl_ActionNames){names, 2};
  return DATAMUNGE_OK;
}

static datamunge_status num_states(const void* self, int* value) {
  (void)self;
  *value = 11;
  return DATAMUNGE_OK;
}

static datamunge_status state(const void* self, int* value) {
  *value = (int)((const Simulation*)self)->state;
  return DATAMUNGE_OK;
}

static datamunge_status
transitions(const void* self, int origin, int action, datamunge_rl_TransitionRow* row) {
  (void)self;
  static const datamunge_rl_Transition next[] = {{.25f, 4, 1, false}, {.75f, 5, -2, true}};
  *row                                        = (datamunge_rl_TransitionRow){next, 2};
  if (origin != 4 || action != 1)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "invalid model index");
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_rl_ActionSpace discrete = {.kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = 3};
  const float                    low[] = {-4, 1}, high[] = {5, 8};
  const datamunge_rl_ActionSpace continuous = {
      .kind = DATAMUNGE_RL_ACTION_CONTINUOUS,
      .dim  = 2,
      .low  = {low + 1, 2, -1},
      .high = {high, 2, 1}};
  Engine                         rng            = {UINT64_MAX - 1, 0};
  const datamunge_rl_ActionDraws draws          = {&rng, draw_raw, draw_uniform};
  int                            index          = -42;
  const datamunge_vec_f32        empty          = datamunge_vec_f32_of(NULL, 0);
  float                          coordinates[2] = {90, 91};
  const datamunge_vec_f32        reversed       = {coordinates + 1, 2, -1};
  CHECK_OK(datamunge_rl_env_sample_action(discrete, &draws, &index, empty));
  CHECK(index == 2 && rng.draws == 1);
  CHECK_STATUS(
      datamunge_rl_env_sample_action(discrete, &draws, &index, reversed),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(index == 2 && rng.draws == 1 && coordinates[0] == 90 && coordinates[1] == 91);
  CHECK_OK(datamunge_rl_env_sample_action(continuous, &draws, &index, reversed));
  CHECK(index == -1 && rng.draws == 3 && coordinates[0] == -1 && coordinates[1] == 2);
  CHECK_OK(datamunge_rl_env_validate_action(discrete, (datamunge_rl_Action){.discrete = 0}));
  CHECK_STATUS(
      datamunge_rl_env_validate_action(discrete, (datamunge_rl_Action){.discrete = 3}),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete action outside space");

  const float out_of_bounds[] = {29, -19};
  CHECK_OK(datamunge_rl_env_validate_action(
      continuous, (datamunge_rl_Action){.continuous = datamunge_cvec_f32_of(out_of_bounds, 2)}));
  const float nonfinite[] = {1, NAN};
  CHECK_STATUS(
      datamunge_rl_env_validate_action(
          continuous, (datamunge_rl_Action){.continuous = datamunge_cvec_f32_of(nonfinite, 2)}),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite continuous action required");
  const datamunge_cvec_f32 no_storage = {NULL, 2, 1};
  CHECK_STATUS(
      datamunge_rl_env_validate_action(continuous, (datamunge_rl_Action){.continuous = no_storage}),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "continuous action dimension");
  const datamunge_rl_ActionSpace bad = {
      .kind = DATAMUNGE_RL_ACTION_CONTINUOUS, .dim = 2, .low = {high, 2, 1}, .high = {low, 2, 1}};
  CHECK_STATUS(
      datamunge_rl_env_sample_action(bad, &draws, &index, reversed), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite increasing action bounds required");
  CHECK(index == -1 && rng.draws == 3 && coordinates[0] == -1 && coordinates[1] == 2);

  size_t count = 19;
  CHECK_STATUS(datamunge_rl_env_checked_count(2, 1, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(count == 19);
  CHECK_OK(datamunge_rl_env_checked_count(2, 5, &count));
  CHECK(count == 2);
  int ticks = 0;
  CHECK_OK(datamunge_rl_env_check_limit(0));
  CHECK_STATUS(datamunge_rl_env_check_limit(-1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!datamunge_rl_env_count_step(0, &ticks) && ticks == 0);
  CHECK(!datamunge_rl_env_count_step(2, &ticks) && ticks == 1);
  CHECK(datamunge_rl_env_count_step(2, &ticks) && ticks == 2);
  ticks = INT_MAX;
  CHECK(datamunge_rl_env_count_step(INT_MAX, &ticks) && ticks == INT_MAX);

  Simulation                sim = {0};
  const datamunge_rl_EnvOps ops = {
      .seed         = seed,
      .reset        = reset,
      .step         = step,
      .action_space = action_space,
      .obs_size     = observation_width,
      .max_steps    = max_steps,
      .name         = name,
      .action_names = action_names};
  const datamunge_rl_TabularEnvOps model      = {num_states, state, transitions};
  const datamunge_rl_EnvOps        incomplete = {.seed = seed, .step = step};
  const datamunge_rl_Env           env        = {&sim, &ops};
  const datamunge_cvec_f32         old        = datamunge_cvec_f32_of(low, 2);
  datamunge_cvec_f32               obs        = old;
  CHECK_STATUS(
      datamunge_rl_Env_reset_seeded((datamunge_rl_Env){&sim, &incomplete}, 4, &obs),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(sim.calls == 0 && obs.data == old.data && obs.size == 2);
  CHECK_OK(datamunge_rl_Env_reset_seeded(env, 15, &obs));
  CHECK(sim.calls == 12 && obs.size == 1 && obs.data[0] == 4);
  CHECK_OK(datamunge_rl_Env_reset(env, &obs));
  CHECK(sim.calls == 122 && obs.data[0] == 4);

  datamunge_rl_StepResult result = {old, 90, true, false};
  CHECK_STATUS(
      datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 2}, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(
      result.obs.data == old.data && result.reward == 90 && result.terminated && !result.truncated);
  CHECK_OK(datamunge_rl_Env_step(env, (datamunge_rl_Action){.discrete = 1}, &result));
  CHECK(result.obs.data[0] == 5 && result.reward == -2 && !result.terminated && result.truncated);
  sim = (Simulation){.fail_seed = true};
  obs = old;
  CHECK_STATUS(datamunge_rl_Env_reset_seeded(env, 4, &obs), DATAMUNGE_DOMAIN_ERROR);
  CHECK(sim.calls == 1 && obs.data == old.data);
  sim = (Simulation){.fail_reset = true};
  CHECK_STATUS(datamunge_rl_Env_reset_seeded(env, 4, &obs), DATAMUNGE_LOGIC_ERROR);
  CHECK(sim.calls == 12 && sim.state == 4 && obs.data == old.data);
  const datamunge_rl_TabularEnv tabular = {env, &model};
  CHECK_OK(datamunge_rl_Env_seed(env, 4));
  CHECK_OK(datamunge_rl_TabularEnv_state(tabular, &index));
  CHECK(index == 4 && sim.calls == 121);
  CHECK_OK(datamunge_rl_TabularEnv_num_states(tabular, &index));
  CHECK(index == 11);
  CHECK_OK(datamunge_rl_Env_obs_size(env, &index));
  CHECK(index == 1);
  CHECK_OK(datamunge_rl_Env_max_steps(env, &index));
  CHECK(index == 5);
  CHECK_OK(datamunge_rl_Env_max_steps((datamunge_rl_Env){&sim, &incomplete}, &index));
  CHECK(index == 0);
  datamunge_rl_ActionSpace desc = {0};
  CHECK_OK(datamunge_rl_Env_action_space(env, &desc));
  CHECK(desc.kind == DATAMUNGE_RL_ACTION_DISCRETE && desc.n == 2);
  datamunge_text text = {0};
  CHECK_OK(datamunge_rl_Env_name(env, &text));
  CHECK(text.size == 4 && memcmp(text.data, "grid", 4) == 0);
  CHECK_OK(datamunge_rl_Env_render(env, &text));
  CHECK(text.size == 0);
  datamunge_rl_ActionNames names = {0};
  CHECK_OK(datamunge_rl_Env_action_names(env, &names));
  CHECK(
      names.size == 2 && names.data[1].size == 7 && memcmp(names.data[1].data, "advance", 7) == 0);
  CHECK_OK(datamunge_rl_Env_action_names((datamunge_rl_Env){&sim, &incomplete}, &names));
  CHECK(names.size == 0);
  datamunge_rl_TransitionRow row = {0};
  CHECK_STATUS(datamunge_rl_TabularEnv_transitions(tabular, 11, 0, &row), DATAMUNGE_OUT_OF_RANGE);
  CHECK(!row.data && !row.size);
  CHECK_OK(datamunge_rl_TabularEnv_transitions(tabular, 4, 1, &row));
  CHECK(row.size == 2 && row.data[0].next_state == 4 && row.data[1].prob == .75f);
  CHECK(row.data[1].terminal && row.data[1].reward == -2 && sim.state == 4);
  return check_finish();
}
