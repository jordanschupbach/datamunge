/** @file td_prediction.h
 *  @brief Tabular TD(0) prediction of a fixed deterministic policy, with work counters,
 *         optional step/episode records and the classic five-state random walk.
 *
 *  Each episode resets the environment, then for at most max_steps transitions applies
 *  V(s) <- V(s) + alpha (r + gamma V(s') - V(s)), with V(s') forced to 0 on a terminal
 *  transition. Every intermediate quantity must stay finite.
 *
 *  C++: datamunge/algorithms/td_prediction.hpp wraps this API.
 *
 *  Reference: R. S. Sutton (1988), Learning to predict by the methods of temporal differences,
 *  Machine Learning 3(1), 9-44; R. S. Sutton and A. G. Barto (2018), Reinforcement Learning,
 *  2nd ed., Example 6.2 (random walk).
 */
#ifndef DATAMUNGE_ALGORITHMS_TD_PREDICTION_H
#define DATAMUNGE_ALGORITHMS_TD_PREDICTION_H

#include <datamunge/algorithms/tabular_rl_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables each); the C++ defaults are 1e6, 1e6, 2e7, 1e6. */
typedef struct datamunge_algorithms_TDPredictionOptions {
  size_t max_states;         /**< Cap on num_states. */
  size_t max_episodes;       /**< Cap on requested episodes. */
  size_t max_transitions;    /**< Cap on step callbacks / TD updates. */
  size_t max_history_values; /**< Cap on captured records and value copies. */
} datamunge_algorithms_TDPredictionOptions;

/** @brief One captured TD update. */
typedef struct datamunge_algorithms_TDPredictionStep {
  size_t episode;    /**< Zero-based episode. */
  size_t step;       /**< Zero-based transition within the episode. */
  size_t state;      /**< Current state. */
  size_t action;     /**< Policy action. */
  size_t next_state; /**< Environment successor. */
  double reward;     /**< Immediate reward. */
  bool terminal;     /**< Terminal flag. */
  double before;     /**< V(state) before the update. */
  double successor;  /**< V(next_state), or 0 at termination. */
  double target;     /**< reward + discount * successor. */
  double error;      /**< target - before. */
  double after;      /**< before + learning_rate * error. */
} datamunge_algorithms_TDPredictionStep;

/** @brief One captured value snapshot (initial zeros, then after each episode). Its values
 *         are at episode_values[k * num_states] for record k of the owning run. */
typedef struct datamunge_algorithms_TDPredictionEpisode {
  size_t episode;      /**< Completed episode count (0 for the initial snapshot). */
  size_t transitions;  /**< Transitions in this episode. */
  double return_value; /**< Undiscounted episode return. */
  bool terminated;     /**< A terminal flag ended the episode. */
  bool truncated;      /**< The step cap ended it. */
} datamunge_algorithms_TDPredictionEpisode;

/** @brief Library-owned values, returns, counters and optional records. Release with
 *         datamunge_algorithms_TDPredictionRun_free(). */
typedef struct datamunge_algorithms_TDPredictionRun {
  double* value;                                     /**< Final state values. */
  size_t num_states;                                 /**< Length of value. */
  double* episode_returns;                           /**< Undiscounted return per episode. */
  size_t episode_count;                              /**< Number of returns. */
  size_t resets;                                     /**< Reset callbacks. */
  size_t transitions;                                /**< Step callbacks and TD updates. */
  size_t terminated;                                 /**< Terminal-ended episodes. */
  size_t truncated;                                  /**< Step-cap-ended episodes. */
  datamunge_algorithms_TDPredictionStep* steps;      /**< Captured updates (NULL unless traced). */
  size_t step_count;                                 /**< Number of captured updates. */
  datamunge_algorithms_TDPredictionEpisode* episodes; /**< Captured snapshots. */
  size_t snapshot_count;                             /**< Number of snapshots. */
  double* episode_values;                            /**< num_states values per snapshot. */
} datamunge_algorithms_TDPredictionRun;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_TDPredictionRun_free(datamunge_algorithms_TDPredictionRun* r);

/** @brief TD(0) evaluation of a deterministic policy.
 *  @param env Environment callbacks.
 *  @param policy Action per state.
 *  @param policy_size Number of policy entries (must equal num_states).
 *  @param params learning_rate in (0, 1], discount in [0, 1], episodes, max_steps.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TD geometry/controls", "TD policy
 *          action"); DATAMUNGE_LENGTH_ERROR ("TD complete geometry", "TD transitions");
 *          DATAMUNGE_OUT_OF_RANGE ("TD reset state", "TD successor state");
 *          DATAMUNGE_DOMAIN_ERROR ("TD finite reward"); DATAMUNGE_OVERFLOW ("TD arithmetic");
 *          a callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_td_prediction_run(
    const datamunge_algorithms_TabularEnvironment* env, const size_t* policy, size_t policy_size,
    datamunge_algorithms_RLParameters params, datamunge_algorithms_TDPredictionOptions options,
    datamunge_algorithms_TDPredictionRun* out);

/** @brief The evaluation with every update and value snapshot recorded.
 *  @param env Environment callbacks.
 *  @param policy Action per state.
 *  @param policy_size Number of policy entries.
 *  @param params Learning controls.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_td_prediction_run(), plus DATAMUNGE_LENGTH_ERROR ("TD
 *          history", "TD initial history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_td_prediction_trace(
    const datamunge_algorithms_TabularEnvironment* env, const size_t* policy, size_t policy_size,
    datamunge_algorithms_RLParameters params, datamunge_algorithms_TDPredictionOptions options,
    datamunge_algorithms_TDPredictionRun* out);

/** @brief State of the five-state random walk (states 0..6, start 3, terminals 0 and 6,
 *         reward 1 on reaching 6), driven by an MT19937-64 stream. */
typedef struct datamunge_algorithms_TDRandomWalk {
  datamunge_random_MersenneTwister64 engine; /**< Coin-flip stream. */
} datamunge_algorithms_TDRandomWalk;

/** @brief Seeds a random walk.
 *  @param walk The walk.
 *  @param seed MT19937-64 seed. */
DATAMUNGE_C_API void datamunge_algorithms_TDRandomWalk_init(datamunge_algorithms_TDRandomWalk* walk, uint64_t seed);

/** @brief Environment view of @p walk (7 states, 1 action); each step draws uniform_u64(0, 1)
 *         and moves right on 1. A step from a non-active state or with action != 0 fails
 *         with DATAMUNGE_OUT_OF_RANGE ("random walk active state/action").
 *  @param walk The walk (must outlive the environment).
 *  @return The environment. */
DATAMUNGE_C_API datamunge_algorithms_TabularEnvironment datamunge_algorithms_td_random_walk_environment(
    datamunge_algorithms_TDRandomWalk* walk);

/** @brief True random-walk values {0, 1/6, ..., 5/6, 0}.
 *  @param out Receives 7 values. */
DATAMUNGE_C_API void datamunge_algorithms_td_random_walk_truth(double out[7]);

/** @brief Root-mean-square error of the five active states against the truth.
 *  @param values 7 values.
 *  @param n Number of values (must be 7).
 *  @param out Receives the RMSE.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("walk RMSE geometry", "walk RMSE finite
 *          values"); DATAMUNGE_OVERFLOW ("TD arithmetic"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_td_random_walk_rmse(const double* values, size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TD_PREDICTION_H */
