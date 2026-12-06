/** @file hindsight_replay_test.c
 *  @brief Verify native future-goal selection, fallback and callback ordering. */
#include <datamunge/rl/hindsight_replay.h>

#include "../check.h"

typedef struct Engine {
  uint32_t value;
  int      draws;
} Engine;

static uint32_t draw(void* user) {
  Engine* e = user;
  ++e->draws;
  return e->value;
}

int main(void) {
  const int32_t            goals[]  = {11, 12, 13, 14};
  const datamunge_cvec_i32 achieved = {goals + 3, 4, -1};
  int64_t                  future   = -2;
  int32_t                  goal     = -2;
  Engine                   engine   = {5, 0};
  CHECK_OK(datamunge_rl_future_hindsight_goal(achieved, 1, 99, 50, draw, &engine, &future, &goal));
  CHECK(future == 3 && goal == 11 && engine.draws == 1);
  CHECK_OK(datamunge_rl_future_hindsight_goal(achieved, 1, 11, 50, draw, &engine, &future, &goal));
  CHECK(future == -1 && goal == 50 && engine.draws == 2);
  CHECK_STATUS(
      datamunge_rl_future_hindsight_goal(achieved, 4, 99, 50, draw, &engine, &future, &goal),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "future_hindsight_goal: invalid episode or time");
  CHECK(future == -1 && goal == 50 && engine.draws == 2);
  return check_finish();
}
