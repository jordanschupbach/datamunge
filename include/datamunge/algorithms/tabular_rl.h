/** @file tabular_rl.h
 *  @brief Native Q-learning, SARSA, and tabular environment fixtures (C++: tabular_rl.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_TABULAR_RL_H
#define DATAMUNGE_ALGORITHMS_TABULAR_RL_H

#include <datamunge/algorithms/tabular_rl_types.h>

DATAMUNGE_C_BEGIN

/** @brief Maximum admitted storage and transition sizes. Each zero disables that cap. */
typedef struct datamunge_algorithms_TabularLimits {
  size_t max_table_entries; /**< State-action table size. */
  size_t max_episodes;      /**< Requested episode count. */
  size_t max_transitions;   /**< Actual sampled transitions. */
  size_t max_trace_entries; /**< Initial Q entries plus actual trace events. */
} datamunge_algorithms_TabularLimits;

/** @brief Optional draw source for a caller that needs a specific distribution mapping. */
typedef struct datamunge_algorithms_TabularDraws {
  datamunge_status (*unit)(void* user, double* out); /**< Draw one value in [0,1). */
  datamunge_status (
      *action)(void* user, size_t count, size_t* out); /**< Draw one integer in [0,count). */
  void* user;                                          /**< Passed to both draws. */
} datamunge_algorithms_TabularDraws;

/** @brief One actual behavior selection. */
typedef struct datamunge_algorithms_TabularAction {
  size_t episode;  /**< Zero-based episode. */
  size_t state;    /**< State at the selection site. */
  size_t action;   /**< Chosen action. */
  double draw;     /**< Actual branch draw. */
  bool   explored; /**< Whether exploration was selected. */
} datamunge_algorithms_TabularAction;

/** @brief One actual transition and additive update. */
typedef struct datamunge_algorithms_TabularUpdate {
  datamunge_algorithms_TabularAction choice; /**< Behavior action used by the transition. */
  size_t                             time;   /**< Zero-based time within the episode. */
  datamunge_algorithms_StepResult    step;   /**< Validated callback result. */
  size_t bootstrap_action; /**< Action used to bootstrap, or zero at termination. */
  double bootstrap;        /**< Next-state value used, or zero at termination. */
  double before;           /**< Previous state-action value. */
  double target;           /**< Computed temporal-difference target. */
  double after;            /**< New state-action value. */
  double episode_return;   /**< Undiscounted return through this update. */
} datamunge_algorithms_TabularUpdate;

/** @brief Observe actual events. An error returned by an observer aborts the run. */
typedef struct datamunge_algorithms_TabularObserver {
  datamunge_status (*initial)(void* user, const double* q, size_t states, size_t actions);
  /**< Optional observer of the initialized table before the first reset. */
  datamunge_status (*selection)(void* user, const datamunge_algorithms_TabularAction* choice);
  /**< Optional SARSA action observer, including selected-but-unused actions. */
  datamunge_status (*update)(void* user, const datamunge_algorithms_TabularUpdate* update);
  /**< Optional update observer for either algorithm. */
  void* user; /**< Observer context. */
} datamunge_algorithms_TabularObserver;

/** @brief Owned training output and actual counters. */
typedef struct datamunge_algorithms_TabularRun {
  double* q;             /**< State-major final table with num_states times num_actions entries. */
  size_t* greedy_policy; /**< Final greedy action per state. */
  double* episode_returns;     /**< One return per requested episode. */
  size_t* episode_steps;       /**< One count per requested episode. */
  bool*   terminated;          /**< One terminal flag per requested episode. */
  size_t  num_states;          /**< Number of states. */
  size_t  num_actions;         /**< Number of actions per state. */
  size_t  episodes;            /**< Number of episodes. */
  size_t  reset_calls;         /**< Actual resets. */
  size_t  transitions;         /**< Actual transitions. */
  size_t  action_selections;   /**< Actual selections, including unused SARSA selections. */
  size_t  exploratory_actions; /**< Selections on the exploration branch. */
  size_t  greedy_actions;      /**< Selections on the greedy branch. */
} datamunge_algorithms_TabularRun;

/** @brief Release a result and clear its fields.
 *  @param run Owned output or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_TabularRun_free(datamunge_algorithms_TabularRun* run);

/** @brief Train an off-policy Q-learning table.
 *  @param env Borrowed reset/step callbacks and dimensions.
 *  @param params Training parameters.
 *  @param limits Admission and actual work limits.
 *  @param draws Optional distribution override. NULL uses the native seeded MT19937-64 source.
 *  @param observer Optional history observer. Non-NULL enables trace admission.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_q_learning_run(
    datamunge_algorithms_TabularEnvironment     env,
    datamunge_algorithms_RLParameters           params,
    datamunge_algorithms_TabularLimits          limits,
    const datamunge_algorithms_TabularDraws*    draws,
    const datamunge_algorithms_TabularObserver* observer,
    datamunge_algorithms_TabularRun*            out);

/** @brief Train an on-policy SARSA table, retaining the actual next-action draw order.
 *  @param env Borrowed reset/step callbacks and dimensions.
 *  @param params Training parameters.
 *  @param limits Admission and actual work limits.
 *  @param draws Optional distribution override. NULL uses the native seeded MT19937-64 source.
 *  @param observer Optional history observer. Non-NULL enables trace admission.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sarsa_run(
    datamunge_algorithms_TabularEnvironment     env,
    datamunge_algorithms_RLParameters           params,
    datamunge_algorithms_TabularLimits          limits,
    const datamunge_algorithms_TabularDraws*    draws,
    const datamunge_algorithms_TabularObserver* observer,
    datamunge_algorithms_TabularRun*            out);

/** @brief Return the first maximum, or zero for an empty row.
 *  @param row Borrowed values.
 *  @param count Length of the row.
 *  @return Selected index. */
DATAMUNGE_C_API size_t datamunge_algorithms_tabular_argmax(const double* row, size_t count);

/** @brief Kind of deterministic tabular fixture. */
typedef enum datamunge_algorithms_TabularFixtureKind {
  DATAMUNGE_TABULAR_CORRIDOR, /**< One-dimensional corridor with two actions. */
  DATAMUNGE_TABULAR_GRID,     /**< Square grid with four actions. */
  DATAMUNGE_TABULAR_CLIFF     /**< Rectangular grid with cliff resets. */
} datamunge_algorithms_TabularFixtureKind;

/** @brief Owned scalar data for deterministic environment callbacks. */
typedef struct datamunge_algorithms_TabularFixture {
  datamunge_algorithms_TabularFixtureKind kind;          /**< Transition rules. */
  size_t                                  rows, columns; /**< Grid or corridor geometry. */
  size_t states, actions; /**< Dimensions of the state-action table. */
  size_t start;           /**< Reset state. */
  double reward;          /**< Ordinary reward. */
  double cliff_reward;    /**< Reward on a cliff transition. */
} datamunge_algorithms_TabularFixture;

/** @brief Validate and initialize a fixture.
 *  @param kind Fixture rules.
 *  @param rows Grid/cliff height; unused for a corridor.
 *  @param columns Corridor length or grid/cliff width.
 *  @param reward Ordinary step reward.
 *  @param cliff_reward Cliff-specific reward.
 *  @param out Receives the initialized fixture.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tabular_fixture(
    datamunge_algorithms_TabularFixtureKind kind,
    size_t                                  rows,
    size_t                                  columns,
    double                                  reward,
    double                                  cliff_reward,
    datamunge_algorithms_TabularFixture*    out);

/** @brief Borrow a fixture as a synchronous environment.
 *  @param fixture Fixture kept alive by the caller.
 *  @return Environment referring to the fixture. */
DATAMUNGE_C_API datamunge_algorithms_TabularEnvironment
datamunge_algorithms_tabular_fixture_environment(datamunge_algorithms_TabularFixture* fixture);

/** @brief A policy rollout observation. The first observation only reports the reset state. */
typedef datamunge_status (*datamunge_algorithms_TabularRolloutObserver)(
    void*  user,
    bool   initial,
    size_t state,
    size_t action,
    double reward);

/** @brief Execute the supplied policy for one deterministic or callback-driven rollout.
 *  @param env Borrowed environment.
 *  @param policy One action per state.
 *  @param count Length of policy.
 *  @param max_steps Maximum transitions.
 *  @param cap Maximum captured logical entries, or zero.
 *  @param observe Optional observer of states and transitions.
 *  @param user Observer context.
 *  @param reward Receives the undiscounted total.
 *  @param terminal Receives whether a terminal transition occurred.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW or
 * a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tabular_policy_rollout(
    datamunge_algorithms_TabularEnvironment     env,
    const size_t*                               policy,
    size_t                                      count,
    size_t                                      max_steps,
    size_t                                      cap,
    datamunge_algorithms_TabularRolloutObserver observe,
    void*                                       user,
    double*                                     reward,
    bool*                                       terminal);

/** @brief Compute the trailing means with an ordered widened sum.
 *  @param returns Input finite returns.
 *  @param count Number of inputs and outputs.
 *  @param window Positive window length.
 *  @param out Disjoint destination for count means.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trailing_return_mean(
    const double* returns,
    size_t        count,
    size_t        window,
    double*       out);

DATAMUNGE_C_END
#endif
