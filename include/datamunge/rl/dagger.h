/** @file dagger.h
 *  @brief Synchronous collection of expert-labeled trajectories. */
#ifndef DATAMUNGE_RL_DAGGER_H
#define DATAMUNGE_RL_DAGGER_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief One expert-labeled visit, emitted in collection order. */
typedef struct datamunge_rl_DaggerVisit {
  int32_t episode;     /**< Zero-based index in the input starts. */
  int32_t state;       /**< Visited nonterminal state. */
  int32_t action;      /**< Action actually taken. */
  int32_t next;        /**< Successor state. */
  int32_t label;       /**< Expert action at state. */
  bool    used_expert; /**< Whether the expert controlled this transition. */
} datamunge_rl_DaggerVisit;

/** @brief Synchronous callbacks sharing a caller-owned context. */
typedef struct datamunge_rl_DaggerCallbacks {
  void* user; /**< Context passed to each callback. */
  /** @brief Store the learner's action for state in out. */
  datamunge_status (*learner)(void* user, int32_t state, int32_t* out);
  /** @brief Store the expert's action in out, even on learner-controlled visits. */
  datamunge_status (*expert)(void* user, int32_t state, int32_t* out);
  /** @brief Store in out the next state for the selected state and action. */
  datamunge_status (*move)(void* user, int32_t state, int32_t action, int32_t* out);
  /** @brief Draw one unsigned value when expert mixing is enabled. */
  uint32_t (*draw)(void* user);
  /** @brief Consume one visit. The visit is borrowed for this call only. */
  datamunge_status (*visit)(void* user, const datamunge_rl_DaggerVisit* visit);
} datamunge_rl_DaggerCallbacks;

/** @brief Collect expert labels along learner- or expert-controlled trajectories.
 *  @param starts Initial states in episode order.
 *  @param goal Terminal state. Visits stop before labeling this state.
 *  @param horizon Positive maximum number of actions per episode.
 *  @param expert_every Zero for learner-only collection, otherwise use the expert when a draw
 *                      modulo this value is zero.
 *  @param callbacks Borrowed callbacks. The draw is required only when expert_every is nonzero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid options, or the first callback
 * error. Visits emitted before an error have already been delivered.
 *  @par Example
 *  @code{.c}
 *  const int32_t start = 0;
 *  datamunge_rl_dagger_collect(datamunge_cvec_i32_of(&start, 1), 1, 2, 0, &callbacks);
 *  @endcode
 *  @par References
 *  Ross et al. (2011), A Reduction of Imitation Learning and Structured Prediction to No-Regret
 *  Online Learning. https://proceedings.mlr.press/v15/ross11a.html
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_dagger_collect(
    datamunge_cvec_i32                  starts,
    int32_t                             goal,
    int32_t                             horizon,
    uint32_t                            expert_every,
    const datamunge_rl_DaggerCallbacks* callbacks);

DATAMUNGE_C_END
#endif
