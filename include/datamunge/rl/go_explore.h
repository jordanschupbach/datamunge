/** @file go_explore.h
 *  @brief Native Go-Explore archive, deterministic replay and observed-edge recovery. */
#ifndef DATAMUNGE_RL_GO_EXPLORE_H
#define DATAMUNGE_RL_GO_EXPLORE_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Discrete environment and exploration dimensions. */
typedef struct datamunge_rl_GoExploreOptions {
  int32_t states;  /**< State count, at least two. */
  int32_t actions; /**< Positive action count. */
  int32_t start;   /**< Initial state. */
  int32_t goal;    /**< Terminal state distinct from start. */
  int32_t rounds;  /**< Positive number of exploration bursts. */
  int32_t burst;   /**< Positive maximum number of actions per burst. */
} datamunge_rl_GoExploreOptions;

/** @brief Caller-owned randomness and deterministic environment transition. */
typedef struct datamunge_rl_GoExploreCallbacks {
  void* user; /**< Borrowed context passed to all callbacks. */
  /** @brief Sample one state using the supplied nonnegative weights. */
  datamunge_status (*select)(void* user, datamunge_cvec_f64 weights, int32_t* state);
  /** @brief Draw one unsigned value for modulo action selection. */
  uint32_t (*draw)(void* user);
  /** @brief Supply one deterministic successor for a state/action pair. */
  datamunge_status (*move)(void* user, int32_t state, int32_t action, int32_t* successor);
} datamunge_rl_GoExploreCallbacks;

/** @brief Select from an ordered, normalized cumulative distribution without allocating it.
 *  @param weights Between one and INT32_MAX finite nonnegative weights with a finite positive sum.
 *  @param unit Uniform variate in [0,1).
 *  @return The first index whose cumulative probability is at least unit.
 */
static inline int32_t datamunge_rl_go_explore_select_unit(datamunge_cvec_f64 weights, double unit) {
  double sum = 0;
  for (size_t i = 0; i < weights.size; ++i)
    sum += datamunge_cvec_f64_get(weights, i);

  double cumulative = 0;
  for (size_t i = 0; i < weights.size - 1; ++i) {
    cumulative += datamunge_cvec_f64_get(weights, i) / sum;
    if (cumulative >= unit)
      return (int32_t)i;
  }
  return (int32_t)(weights.size - 1);
}

/** @brief One owned archive path. An occupied path may have no actions. */
typedef struct datamunge_rl_GoExplorePath {
  int32_t* actions;  /**< Contiguous action sequence, or NULL if empty. */
  size_t   length;   /**< Number of actions. */
  bool     occupied; /**< Whether the cell has been discovered. */
} datamunge_rl_GoExplorePath;

/** @brief Owned exploration outputs. Release with datamunge_rl_GoExploreResult_free(). */
typedef struct datamunge_rl_GoExploreResult {
  datamunge_rl_GoExplorePath* paths; /**< One path per state. */
  int32_t*                    edges; /**< Row-major states by actions, with -1 for unknown edges. */
  int32_t*                    trace; /**< Row-major rounds by burst+1, with -1 for unused steps. */
  int32_t*                    coverage;         /**< Archive size after each burst. */
  int32_t                     first_goal_round; /**< First zero-based goal discovery, or -1. */
  size_t                      states;           /**< Number of path records. */
} datamunge_rl_GoExploreResult;

/** @brief Revisit archived states and explore from them using deterministic replay.
 *  @param options Environment geometry and burst schedule.
 *  @param callbacks Borrowed callbacks. The selector must choose a positive-weight state.
 *  @param out Receives an owned archive on success; unchanged on error.
 *  @return DATAMUNGE_OK or the first input, capacity, allocation, replay or callback error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_rl_GoExploreOptions options = {2, 1, 0, 1, 1, 1};
 *  datamunge_rl_GoExploreResult result = {0};
 *  if (datamunge_rl_go_explore(options, &callbacks, &result) == DATAMUNGE_OK)
 *    datamunge_rl_GoExploreResult_free(&result);
 *  @endcode
 *  @par References
 *  Ecoffet et al. (2021), First return, then explore. doi:10.1038/s41586-020-03157-9
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_go_explore(
    datamunge_rl_GoExploreOptions          options,
    const datamunge_rl_GoExploreCallbacks* callbacks,
    datamunge_rl_GoExploreResult*          out);

/** @brief Release an owned archive and zero its fields.
 *  @param result Owned or zeroed result, or NULL.
 *  @par Example
 *  See datamunge_rl_go_explore().
 */
DATAMUNGE_C_API void datamunge_rl_GoExploreResult_free(datamunge_rl_GoExploreResult* result);

/** @brief Recover shortest-path actions on a ragged or rectangular observed graph.
 *  @param edges Successor rows in state order, with -1 for unobserved edges.
 *  @param states Number of rows.
 *  @param goal Valid goal state.
 *  @param labels Writable result of length states, disjoint from the edge views.
 *                The goal and unreachable states retain -1.
 *  @return DATAMUNGE_OK or the first input, capacity or allocation error. Labels are unchanged
 *          on error. Predecessor ties use increasing state then action order.
 *  @par Example
 *  @code{.c}
 *  const int32_t first[] = {-1, 1}, second[] = {-1, -1};
 *  const datamunge_cvec_i32 edges[] = {datamunge_cvec_i32_of(first, 2),
 *                                    datamunge_cvec_i32_of(second, 2)};
 *  int32_t actions[2];
 *  datamunge_rl_observed_recovery_actions(edges, 2, 1, datamunge_vec_i32_of(actions, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_observed_recovery_actions(
    const datamunge_cvec_i32* edges,
    size_t                    states,
    int32_t                   goal,
    datamunge_vec_i32         labels);

DATAMUNGE_C_END
#endif
