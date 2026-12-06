/** @file hindsight_replay.c
 *  @brief Canonical future-goal selection and random-draw ordering. */
#include <datamunge/rl/hindsight_replay.h>

datamunge_status datamunge_rl_future_hindsight_goal(
    datamunge_cvec_i32         achieved,
    size_t                     time,
    int32_t                    state,
    int32_t                    original_goal,
    datamunge_rl_HindsightDraw draw,
    void*                      engine,
    int64_t*                   future,
    int32_t*                   goal) {
  if (!datamunge_rl_hindsight_window_valid(achieved.size, time) || !achieved.data || !draw ||
      !future || !goal)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_HINDSIGHT_OPTIONS_ERROR);
  const datamunge_rl_HindsightGoal result =
      datamunge_rl_hindsight_select(achieved, time, state, original_goal, draw(engine));
  *future = result.future;
  *goal   = result.goal;
  return DATAMUNGE_OK;
}
