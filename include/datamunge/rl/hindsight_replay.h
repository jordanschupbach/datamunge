/** @file hindsight_replay.h
 *  @brief Future-goal relabeling for discrete hindsight replay. */
#ifndef DATAMUNGE_RL_HINDSIGHT_REPLAY_H
#define DATAMUNGE_RL_HINDSIGHT_REPLAY_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief One unsigned draw from the caller's random engine. */
typedef uint32_t (*datamunge_rl_HindsightDraw)(void* engine);

/** @brief Sample from the current successor through the final successor of the episode.
 *  @param achieved Achieved goals in episode order.
 *  @param time Index of the current transition.
 *  @param state State before the transition.
 *  @param original_goal Original goal to retain if the drawn goal equals state.
 *  @param draw Callback called exactly once for valid inputs.
 *  @param engine Context passed to draw.
 *  @param future Receives the chosen transition index, or -1 on fallback.
 *  @param goal Receives the chosen or original goal.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid arguments.
 *  @par Example
 *  @code{.c}
 *  const int32_t achieved[] = {4, 5};
 *  int64_t future;
 *  int32_t goal;
 *  datamunge_rl_future_hindsight_goal(datamunge_cvec_i32_of(achieved, 2), 1,
 *      4, 7, draw, engine, &future, &goal); // future = 1, goal = 5
 *  @endcode
 *  @par References
 *  Andrychowicz et al. (2017), Hindsight Experience Replay. https://arxiv.org/abs/1707.01495
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_future_hindsight_goal(
    datamunge_cvec_i32         achieved,
    size_t                     time,
    int32_t                    state,
    int32_t                    original_goal,
    datamunge_rl_HindsightDraw draw,
    void*                      engine,
    int64_t*                   future,
    int32_t*                   goal);

/** @brief Check the future window before consuming a random draw. */
static inline bool datamunge_rl_hindsight_window_valid(size_t size, size_t time) {
  return time < size && size <= UINT32_MAX;
}

/** @brief Diagnostic for invalid future-goal selection options. */
#define DATAMUNGE_RL_HINDSIGHT_OPTIONS_ERROR "future_hindsight_goal: invalid episode or time"

/** @brief Index and goal produced by a validated draw. */
typedef struct datamunge_rl_HindsightGoal {
  int64_t future; /**< Chosen index, or -1 on fallback. */
  int32_t goal;   /**< Chosen goal, or the episode's original goal. */
} datamunge_rl_HindsightGoal;

/** @brief Select from a validated future window using one draw from the caller's engine. */
static inline datamunge_rl_HindsightGoal datamunge_rl_hindsight_select(
    datamunge_cvec_i32 achieved,
    size_t             time,
    int32_t            state,
    int32_t            original_goal,
    uint32_t           draw) {
  const size_t  index     = time + draw % (uint32_t)(achieved.size - time);
  const int32_t candidate = datamunge_cvec_i32_get(achieved, index);
  if (candidate == state) {
    const datamunge_rl_HindsightGoal fallback = {-1, original_goal};
    return fallback;
  }
  const datamunge_rl_HindsightGoal chosen = {(int64_t)index, candidate};
  return chosen;
}

DATAMUNGE_C_END
#endif
