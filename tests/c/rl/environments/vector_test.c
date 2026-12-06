/** @file vector_test.c
 *  @brief Verify vector construction, prevalidation, auto-reset and worker recovery. */
#include <datamunge/rl/environments/vector.h>

#include "../../check.h"

enum { rows = 4 };

typedef struct Child {
  uint64_t seed;
  int      seeded;
  int      steps;
  int      resets;
  int      width;
  int      choices;
  float    value;
  bool     fail;
} Child;

typedef struct Fixture {
  Child children[rows];
  int   calls;
  int   begins;
  int   failures[rows];
  float obs[rows];
  float final[rows];
  float rewards[rows];
  bool  terminated[rows];
  bool  truncated[rows];
} Fixture;

static datamunge_status seed(void* user, uint64_t value) {
  Child* child = user;
  child->seed  = value;
  child->seeded++;
  return DATAMUNGE_OK;
}

static datamunge_status width(const void* user, int* value) {
  *value = ((const Child*)user)->width;
  return DATAMUNGE_OK;
}

static datamunge_status action_space(const void* user, datamunge_rl_ActionSpace* space) {
  *space = (datamunge_rl_ActionSpace){.kind = DATAMUNGE_RL_ACTION_DISCRETE,
                                      .n    = ((const Child*)user)->choices};
  return DATAMUNGE_OK;
}

static datamunge_status reset(void* user, datamunge_cvec_f32* obs) {
  Child* child = user;
  ++child->resets;
  child->value = 100 + (float)child->resets;
  *obs         = datamunge_cvec_f32_of(&child->value, 1);
  return DATAMUNGE_OK;
}

static datamunge_status
step(void* user, datamunge_rl_Action action, datamunge_rl_StepResult* result) {
  Child* child = user;
  if (child->fail)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "worker rejected step");
  ++child->steps;
  child->value = (float)child->steps;
  *result      = (datamunge_rl_StepResult){
      datamunge_cvec_f32_of(&child->value, 1), -1, action.discrete == 1, action.discrete == 2};
  return DATAMUNGE_OK;
}

static datamunge_status factory(void* user, int row, datamunge_rl_Env* out) {
  Fixture* fixture = user;
  if (fixture->calls++ != row || (row && fixture->children[row - 1].seeded != 1))
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unexpected factory order");
  static const datamunge_rl_EnvOps ops = {
      .seed = seed, .reset = reset, .step = step, .action_space = action_space, .obs_size = width};
  *out = (datamunge_rl_Env){&fixture->children[row], &ops};
  return DATAMUNGE_OK;
}

static datamunge_status begin(void* user, int count) {
  Fixture* fixture = user;
  if (count != rows)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unexpected row count");
  fixture->begins++;
  for (int row = 0; row < rows; ++row)
    fixture->final[row] = -42;
  return DATAMUNGE_OK;
}

static datamunge_status observe(void* user, int row, datamunge_cvec_f32 obs) {
  Fixture* fixture = user;
  if (obs.size != 1)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unexpected observation width");
  fixture->obs[row] = datamunge_cvec_f32_get(obs, 0);
  return DATAMUNGE_OK;
}

static datamunge_status collect(void* user, int row, const datamunge_rl_StepResult* result) {
  Fixture* fixture         = user;
  fixture->rewards[row]    = result->reward;
  fixture->terminated[row] = result->terminated;
  fixture->truncated[row]  = result->truncated;
  if (result->terminated || result->truncated)
    fixture->final[row] = datamunge_cvec_f32_get(result->obs, 0);
  else
    fixture->obs[row] = datamunge_cvec_f32_get(result->obs, 0);
  return DATAMUNGE_OK;
}

static void failure(void* user, int row) {
  ++((Fixture*)user)->failures[row];
}

static Fixture fresh(void) {
  Fixture fixture = {0};
  for (int i = 0; i < rows; ++i) {
    fixture.children[i].width   = 1;
    fixture.children[i].choices = 3;
  }
  return fixture;
}

int main(void) {
  CHECK(datamunge_rl_VecEnv_size(NULL) == 0);
  datamunge_rl_VecEnv_free(NULL);
  for (int threads = 1; threads <= 3; threads += 2) {
    Fixture              fixture = fresh();
    datamunge_rl_VecEnv* env     = NULL;
    CHECK_OK(datamunge_rl_VecEnv_create(factory, &fixture, rows, UINT64_MAX - 1, threads, &env));
    CHECK(datamunge_rl_VecEnv_size(env) == rows);
    CHECK(fixture.calls == rows);
    for (int i = 0; i < rows; ++i) {
      datamunge_rl_Env child = {0};
      CHECK_OK(datamunge_rl_VecEnv_child(env, i, &child));
      CHECK(child.self == &fixture.children[i]);
      CHECK(fixture.children[i].seed == UINT64_MAX - 1 + (uint64_t)i);
    }
    datamunge_rl_Env child = {0};
    CHECK_STATUS(datamunge_rl_VecEnv_child(env, rows, &child), DATAMUNGE_OUT_OF_RANGE);
    CHECK_STR(datamunge_last_error(), "environment index");
    const datamunge_rl_VecSinks sinks  = {&fixture, begin, observe, collect, failure};
    int                         failed = 20;
    CHECK_OK(datamunge_rl_VecEnv_reset(env, &sinks, &failed));
    CHECK(failed == -1 && fixture.begins == 1);
    CHECK(fixture.obs[0] == 101 && fixture.obs[3] == 101);

    datamunge_rl_Action actions[] = {
        {.discrete = 0}, {.discrete = 1}, {.discrete = 2}, {.discrete = 3}};
    CHECK_STATUS(
        datamunge_rl_VecEnv_step(env, actions, rows, &sinks, &failed), DATAMUNGE_INVALID_ARGUMENT);
    CHECK(failed == -1 && fixture.begins == 1 && fixture.children[0].steps == 0);
    actions[3].discrete = 0;
    CHECK_OK(datamunge_rl_VecEnv_step(env, actions, rows, &sinks, &failed));
    CHECK(failed == -1 && fixture.begins == 2);
    CHECK(
        fixture.obs[0] == 1 && fixture.obs[1] == 102 && fixture.obs[2] == 102 &&
        fixture.obs[3] == 1);
    CHECK(fixture.final[0] == -42 && fixture.final[1] == 1 && fixture.final[2] == 1);
    CHECK(fixture.rewards[1] == -1 && fixture.terminated[1] && !fixture.truncated[1]);
    CHECK(!fixture.terminated[2] && fixture.truncated[2]);

    fixture.children[1].fail = true;
    CHECK_STATUS(
        datamunge_rl_VecEnv_step(env, actions, rows, &sinks, &failed), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "worker rejected step");
    CHECK(failed == 1 && fixture.failures[1] == 1 && fixture.children[0].steps == 2);
    CHECK(fixture.children[1].steps == 1 && fixture.children[3].steps == (threads == 1 ? 1 : 2));
    fixture.children[1].fail = false;
    CHECK_OK(datamunge_rl_VecEnv_step(env, actions, rows, &sinks, &failed));
    CHECK(failed == -1 && fixture.children[0].steps == 3 && fixture.children[1].steps == 2);
    datamunge_rl_VecEnv_free(env);
  }

  Fixture bad              = fresh();
  bad.children[2].choices  = 2;
  datamunge_rl_VecEnv* env = NULL;
  CHECK_STATUS(
      datamunge_rl_VecEnv_create(factory, &bad, rows, 7, 3, &env), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heterogeneous vector environment geometry");
  CHECK(!env && bad.calls == 3 && bad.children[1].seeded == 1 && bad.children[2].seeded == 0);
  CHECK_STATUS(
      datamunge_rl_VecEnv_create(NULL, &bad, rows, 7, 1, &env), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
