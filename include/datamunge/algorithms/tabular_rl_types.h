/** @file tabular_rl_types.h
 *  @brief Shared types for the tabular reinforcement-learning solvers (Q-learning, SARSA, TD
 *         prediction): an environment of synchronous reset/step callbacks over integer states and
 *         actions, one transition, and the training parameters.
 *
 *  C++: datamunge/algorithms/tabular_rl_types.hpp holds the C++ counterparts (StepResult,
 *  TabularEnvironment with std::function callbacks, RLParameters).
 *
 *  Reference: Sutton and Barto (2018), Reinforcement Learning: An Introduction, 2nd ed., ch. 6.
 */
#ifndef DATAMUNGE_ALGORITHMS_TABULAR_RL_TYPES_H
#define DATAMUNGE_ALGORITHMS_TABULAR_RL_TYPES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One environment transition. */
typedef struct datamunge_algorithms_StepResult {
  size_t next_state; /**< Returned state id. */
  double reward;     /**< Immediate reward. */
  bool terminal;     /**< Whether the episode ends. */
} datamunge_algorithms_StepResult;

/** @brief Starts an episode: writes the initial state to @p state. A non-OK status aborts the solver. */
typedef datamunge_status (*datamunge_algorithms_TabularReset)(size_t* state, void* user);

/** @brief Applies @p action in @p state, writing the transition to @p out. A non-OK status aborts the solver. */
typedef datamunge_status (*datamunge_algorithms_TabularStep)(size_t state, size_t action,
                                                             datamunge_algorithms_StepResult* out, void* user);

/** @brief A borrowed environment. */
typedef struct datamunge_algorithms_TabularEnvironment {
  size_t num_states;                       /**< State count. */
  size_t num_actions;                      /**< Per-state action count. */
  datamunge_algorithms_TabularReset reset; /**< Initial-state callback. */
  datamunge_algorithms_TabularStep step;   /**< Transition callback. */
  void* user;                              /**< Passed to both callbacks. */
} datamunge_algorithms_TabularEnvironment;

/** @brief Training parameters. */
typedef struct datamunge_algorithms_RLParameters {
  double learning_rate; /**< Temporal-difference step size (default 0.1). */
  double discount;      /**< Future reward discount (default 0.99). */
  double epsilon;       /**< Exploration probability (default 0.1). */
  size_t episodes;      /**< Training episodes (default 500). */
  size_t max_steps;     /**< Per-episode transition cap (default 1000). */
  uint64_t seed;        /**< Behaviour-generator seed (default 0). */
} datamunge_algorithms_RLParameters;

/** @brief Returns the default parameters (the C++ RLParameters member defaults). */
static inline datamunge_algorithms_RLParameters datamunge_algorithms_RLParameters_default(void) {
  datamunge_algorithms_RLParameters p = {0.1, 0.99, 0.1, 500, 1000, 0};
  return p;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TABULAR_RL_TYPES_H */
