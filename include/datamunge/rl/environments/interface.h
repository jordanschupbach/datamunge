/** @file interface.h
 *  @brief Native action spaces, transitions and per-episode time limits. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_INTERFACE_H
#define DATAMUNGE_RL_ENVIRONMENTS_INTERFACE_H

#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Whether a simulation accepts discrete indices or continuous coordinates. */
typedef enum datamunge_rl_ActionKind {
  DATAMUNGE_RL_ACTION_DISCRETE   = 0, /**< An index in the discrete action set. */
  DATAMUNGE_RL_ACTION_CONTINUOUS = 1  /**< A vector with the declared width. */
} datamunge_rl_ActionKind;

/** @brief A borrowed action passed synchronously to an environment.
 *  @par Example
 *  See datamunge_rl_env_validate_action().
 */
typedef struct datamunge_rl_Action {
  int                discrete;   /**< Discrete index, ignored for a continuous space. */
  datamunge_cvec_f32 continuous; /**< Borrowed coordinates, empty for discrete actions. */
} datamunge_rl_Action;

/** @brief A borrowed action-space descriptor.
 *  Continuous bounds may be omitted when only the action shape is needed.
 *  @par Example
 *  See datamunge_rl_env_validate_action().
 */
typedef struct datamunge_rl_ActionSpace {
  datamunge_rl_ActionKind kind; /**< Discrete or continuous. */
  int                     n;    /**< Number of discrete choices. */
  int                     dim;  /**< Number of continuous coordinates. */
  datamunge_cvec_f32      low;  /**< Borrowed lower endpoints. */
  datamunge_cvec_f32      high; /**< Borrowed upper endpoints. */
} datamunge_rl_ActionSpace;

/** @brief One environment transition with observation borrowed from the environment.
 *  @par Example
 *  See datamunge_rl_Env_step().
 */
typedef struct datamunge_rl_StepResult {
  datamunge_cvec_f32 obs;    /**< Next observation, valid until the next mutation or destruction. */
  float              reward; /**< Immediate reward. */
  bool               terminated; /**< The simulation reached an MDP terminal state. */
  bool               truncated;  /**< An external limit cut the episode short. */
} datamunge_rl_StepResult;

/** @brief Borrowed labels in action or coordinate order.
 *  @par Example
 *  See datamunge_rl_Env_action_names().
 */
typedef struct datamunge_rl_ActionNames {
  const datamunge_text* data; /**< Borrowed sequence of label views. */
  size_t                size; /**< Number of labels. */
} datamunge_rl_ActionNames;

/** @brief Synchronous operations on an environment's borrowed context.
 *  @par Example
 *  See datamunge_rl_Env_reset_seeded().
 */
typedef struct datamunge_rl_EnvOps {
  /** @brief Reseed the environment without resetting the episode. */
  datamunge_status (*seed)(void* self, uint64_t seed);
  /** @brief Start an episode and borrow the first observation. */
  datamunge_status (*reset)(void* self, datamunge_cvec_f32* obs);
  /** @brief Apply the borrowed action once and return observation, reward and end flags. */
  datamunge_status (*step)(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* result);
  /** @brief Borrow the action descriptor and its bound arrays. */
  datamunge_status (*action_space)(const void* self, datamunge_rl_ActionSpace* space);
  /** @brief Return the flattened observation width. */
  datamunge_status (*obs_size)(const void* self, int* size);
  /** @brief Return the time limit. Missing callback means unlimited. */
  datamunge_status (*max_steps)(const void* self, int* limit);
  /** @brief Borrow the human-readable simulation name. */
  datamunge_status (*name)(const void* self, datamunge_text* text);
  /** @brief Borrow the current ASCII rendering. Missing callback gives empty text. */
  datamunge_status (*render)(const void* self, datamunge_text* text);
  /** @brief Borrow the action labels. Missing callback gives an empty list. */
  datamunge_status (*action_names)(const void* self, datamunge_rl_ActionNames* names);
} datamunge_rl_EnvOps;

/** @brief Borrow a simulation and its operation table without owning either.
 *  Serialize mutations of the same simulation. A stateless environment can use a null context.
 *  @par Example
 *  See datamunge_rl_Env_reset_seeded().
 */
typedef struct datamunge_rl_Env {
  void*                      self; /**< Borrowed simulation context. */
  const datamunge_rl_EnvOps* ops;  /**< Borrowed operations, valid for the handle's lifetime. */
} datamunge_rl_Env;

/** @brief Start an episode, retaining the simulation's current random stream.
 *  @param env Borrowed simulation with a reset operation.
 *  @param obs Receives a view valid until the next mutation or destruction of the simulation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error.
 *          On failure obs is unchanged.
 *  @par Example
 *  See datamunge_rl_Env_reset_seeded().
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Env_reset(datamunge_rl_Env env, datamunge_cvec_f32* obs);

/** @brief Reseed the simulation and start a new episode in that order.
 *  @param env Borrowed simulation with seed and reset operations.
 *  @param seed Seed passed to the simulation.
 *  @param obs Receives a view valid until the next mutation or destruction of the simulation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the first callback error.
 *          On failure obs is unchanged. If reset fails, the seed operation has already run.
 *  @par Example
 *  @code{.c}
 *  static datamunge_status set_seed(void* self, uint64_t seed) {
 *    *(float*)self = (float)(seed % 4);
 *    return DATAMUNGE_OK;
 *  }
 *  static datamunge_status reset_env(void* self, datamunge_cvec_f32* obs) {
 *    *obs = datamunge_cvec_f32_of(self, 1);
 *    return DATAMUNGE_OK;
 *  }
 *  // In the caller
 *  float state = 0;
 *  const datamunge_rl_EnvOps ops = {.seed = set_seed, .reset = reset_env};
 *  const datamunge_rl_Env env = {&state, &ops};
 *  datamunge_cvec_f32 obs;
 *  datamunge_rl_Env_reset_seeded(env, 6, &obs);
 *  // obs.data[0] = 2
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Env_reset_seeded(datamunge_rl_Env env, uint64_t seed, datamunge_cvec_f32* obs);

/** @brief Advance a simulation once through its step operation.
 *  @param env Borrowed simulation with a step operation.
 *  @param action Action in the declared environment space. The simulation validates it.
 *  @param result Receives the step result and its borrowed observation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error.
 *          On failure result is unchanged.
 *  @par Example
 *  See datamunge_rl_Env_reset_seeded() for constructing a handle. A step call after reset
 *  is `datamunge_rl_Env_step(env, action, &result)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Env_step(
    datamunge_rl_Env         env,
    datamunge_rl_Action      action,
    datamunge_rl_StepResult* result);

/** @brief Reseed a simulation without starting a new episode.
 *  @param env Borrowed simulation with a seed operation.
 *  @param seed Value passed to the operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error.
 *  @par Example
 *  See datamunge_rl_Env_reset_seeded().
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Env_seed(datamunge_rl_Env env, uint64_t seed);

/** @brief Borrow the action-space descriptor.
 *  @param env Borrowed simulation with an action-space operation.
 *  @param space Receives the descriptor. Consume its borrowed bounds before another operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_action_space(env, &space)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Env_action_space(datamunge_rl_Env env, datamunge_rl_ActionSpace* space);

/** @brief Read the flattened observation width.
 *  @param env Borrowed simulation with an observation-width operation.
 *  @param size Receives the width.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_obs_size(env, &size)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Env_obs_size(datamunge_rl_Env env, int* size);

/** @brief Read the time limit, with zero for an unlimited environment.
 *  @param env Borrowed simulation.
 *  @param limit Receives the limit, or zero if the operation is omitted.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_max_steps(env, &limit)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Env_max_steps(datamunge_rl_Env env, int* limit);

/** @brief Borrow the human-readable simulation name.
 *  @param env Borrowed simulation with a name operation.
 *  @param text Receives the name bytes. Consume the view before another operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_name(env, &name)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Env_name(datamunge_rl_Env env, datamunge_text* text);

/** @brief Borrow the ASCII rendering of the current state.
 *  @param env Borrowed simulation.
 *  @param text Receives the rendering, or empty if the operation is omitted. Consume before another
 * operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_render(env, &text)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Env_render(datamunge_rl_Env env, datamunge_text* text);

/** @brief Borrow labels for discrete actions or continuous action coordinates.
 *  @param env Borrowed simulation.
 *  @param names Receives the labels, or an empty view if the operation is omitted. Consume before
 * another operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing an environment handle, call `datamunge_rl_Env_action_names(env, &names)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Env_action_names(datamunge_rl_Env env, datamunge_rl_ActionNames* names);

/** @brief One probability, reward and successor record from a finite MDP.
 *  @par Example
 *  See datamunge_rl_TabularEnv_transitions().
 */
typedef struct datamunge_rl_Transition {
  float prob;       /**< Transition probability. */
  int   next_state; /**< Successor state index. */
  float reward;     /**< Immediate reward. */
  bool  terminal;   /**< Whether the transition reaches a terminal state. */
} datamunge_rl_Transition;

/** @brief One borrowed row of possible outcomes.
 *  @par Example
 *  See datamunge_rl_TabularEnv_transitions().
 */
typedef struct datamunge_rl_TransitionRow {
  const datamunge_rl_Transition* data; /**< Contiguous outcome records. */
  size_t                         size; /**< Number of records. */
} datamunge_rl_TransitionRow;

/** @brief Read-only operations on a finite-state environment.
 *  @par Example
 *  See datamunge_rl_TabularEnv_transitions().
 */
typedef struct datamunge_rl_TabularEnvOps {
  /** @brief Return the number of states in the model. */
  datamunge_status (*num_states)(const void* self, int* count);
  /** @brief Return the current state index. */
  datamunge_status (*state)(const void* self, int* state);
  /** @brief Borrow the ordered outcomes for a state and action. */
  datamunge_status (
      *transitions)(const void* self, int state, int action, datamunge_rl_TransitionRow* row);
} datamunge_rl_TabularEnvOps;

/** @brief Borrow a finite-state model alongside the simulation. The model uses the same context.
 *  @par Example
 *  See datamunge_rl_TabularEnv_transitions().
 */
typedef struct datamunge_rl_TabularEnv {
  datamunge_rl_Env                  env;   /**< Borrowed simulation and common operations. */
  const datamunge_rl_TabularEnvOps* model; /**< Borrowed finite-state operations. */
} datamunge_rl_TabularEnv;

/** @brief Read the number of states.
 *  @param env Borrowed finite-state environment.
 *  @param count Receives the state count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing a tabular environment handle, call `datamunge_rl_TabularEnv_num_states(env,
 * &count)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_TabularEnv_num_states(datamunge_rl_TabularEnv env, int* count);

/** @brief Read the current state index.
 *  @param env Borrowed finite-state environment.
 *  @param state Receives the state index.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After reset, call `datamunge_rl_TabularEnv_state(env, &state)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_TabularEnv_state(datamunge_rl_TabularEnv env, int* state);

/** @brief Borrow ordered outcomes for a state and action without advancing the simulation.
 *  @param env Borrowed finite-state environment.
 *  @param state State index passed to the model.
 *  @param action Discrete action index passed to the model.
 *  @param row Receives the outcome view. Consume it before another operation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or the callback error. Output is unchanged on
 * failure.
 *  @par Example
 *  After constructing a tabular environment handle, call `datamunge_rl_TabularEnv_transitions(env,
 * 0, 0, &row)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_TabularEnv_transitions(
    datamunge_rl_TabularEnv     env,
    int                         state,
    int                         action,
    datamunge_rl_TransitionRow* row);

/** @brief A caller-owned random stream for sampling an action.
 *  These callbacks have no failure return. The caller supplies the distribution implementation.
 *  @par Example
 *  See datamunge_rl_env_sample_action().
 */
typedef struct datamunge_rl_ActionDraws {
  void* user;                  /**< Borrowed random stream context. */
  uint64_t (*raw)(void* user); /**< One unsigned word for modulo action selection. */
  float (*uniform)(void* user, float low, float high); /**< Draw from the requested interval. */
} datamunge_rl_ActionDraws;

/** @brief Check that an action matches the space's shape and has finite coordinates.
 *  Continuous coordinates may lie outside the bounds. Environments choose how to clip them.
 *  @param space Declared action space. The bound arrays are unused.
 *  @param action Borrowed action to validate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const datamunge_rl_ActionSpace space = { .kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = 3 };
 *  const datamunge_rl_Action action = { .discrete = 1 };
 *  datamunge_rl_env_validate_action(space, action);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_env_validate_action(datamunge_rl_ActionSpace space, datamunge_rl_Action action);

/** @brief Sample a discrete or continuous action after validating geometry and outputs.
 *  @param space Declared action count or finite increasing coordinate bounds.
 *  @param draws Borrowed callbacks. Supply raw for discrete spaces and uniform for continuous
 * spaces.
 *  @param discrete Receives the discrete index or -1 for continuous.
 *  @param continuous Writable coordinate view for continuous spaces, empty for discrete spaces.
 *                    Its elements must be distinct and disjoint from the bounds.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. No draws or output changes on validation
 * error.
 *  @par Example
 *  @code{.c}
 *  static uint64_t next_action_word(void* state) {
 *    uint64_t* word = state;
 *    return (*word)++;
 *  }
 *  // In the caller
 *  uint64_t word = 5;
 *  const datamunge_rl_ActionDraws draws = { &word, next_action_word, NULL };
 *  const datamunge_rl_ActionSpace space = { .kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = 3 };
 *  int action;
 *  datamunge_rl_env_sample_action(space, &draws, &action, datamunge_vec_f32_of(NULL, 0));
 *  // action = 2
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_env_sample_action(
    datamunge_rl_ActionSpace        space,
    const datamunge_rl_ActionDraws* draws,
    int*                            discrete,
    datamunge_vec_f32               continuous);

/** @brief Validate a nonnegative episode time limit. Zero disables counting.
 *  @param limit Maximum counted steps, or zero for unlimited.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_rl_env_count_step().
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_env_check_limit(int limit);

/** @brief Validate a positive extent before converting to an allocation size.
 *  @param count Requested number of elements.
 *  @param maximum Inclusive upper bound.
 *  @param size Receives the checked extent on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  size_t size;
 *  datamunge_rl_env_checked_count(8, 1000000, &size);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_env_checked_count(int count, int maximum, size_t* size);

/** @brief Advance one finite time-limit check and indicate whether the limit has been reached.
 *  Start a new episode with a counter of zero. Simulations that stop immediately on a terminal
 *  transition can skip this call for that transition.
 *  @param limit Validated nonnegative maximum step count. Zero leaves the counter untouched.
 *  @param steps Nonnegative counter, incremented for a finite limit and saturated at INT_MAX.
 *  @return Whether the finite limit has been reached.
 *  @par Example
 *  @code{.c}
 *  int steps = 0;
 *  bool truncated = datamunge_rl_env_count_step(1, &steps);
 *  // truncated is true and steps is 1
 *  @endcode
 */
DATAMUNGE_C_INLINE bool datamunge_rl_env_count_step(int limit, int* steps) {
  if (limit <= 0)
    return false;
  if (*steps < INT_MAX)
    ++*steps;
  return *steps >= limit;
}

DATAMUNGE_C_END

/** @brief Reset through a validated operation table and publish only its successful output. */
static inline datamunge_status datamunge_rl_env_reset_impl(
    datamunge_rl_Env    env,
    datamunge_cvec_f32* obs) {
  datamunge_cvec_f32 next = datamunge_cvec_f32_of(NULL, 0);
  DATAMUNGE_TRY(env.ops->reset(env.self, &next));
  *obs = next;
  return DATAMUNGE_OK;
}

/** @brief Reseed and reset through an operation table validated by the caller. */
static inline datamunge_status
datamunge_rl_env_reset_seeded_impl(datamunge_rl_Env env, uint64_t seed, datamunge_cvec_f32* obs) {
  DATAMUNGE_TRY(env.ops->seed(env.self, seed));
  return datamunge_rl_env_reset_impl(env, obs);
}

/** @brief Test finiteness with the current language's Float32 math header. */
static inline bool datamunge_rl_env_finite_impl(float value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Check that the number of discrete actions is positive. */
static inline datamunge_status datamunge_rl_env_check_discrete_impl(int count, const char* error) {
  return count > 0 ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
}

/** @brief Check aligned bound geometry and optionally validate the finite increasing endpoints. */
static inline datamunge_status datamunge_rl_env_check_bounds_impl(
    size_t             dim,
    datamunge_cvec_f32 low,
    datamunge_cvec_f32 high,
    bool               values,
    const char*        geometry_error) {
  if (low.size != dim || high.size != dim || (dim && (!low.data || !high.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", geometry_error);
  if (values)
    for (size_t i = 0; i < dim; ++i) {
      const float lo = datamunge_cvec_f32_get(low, i), hi = datamunge_cvec_f32_get(high, i);
      if (!datamunge_rl_env_finite_impl(lo) || !datamunge_rl_env_finite_impl(hi) || lo >= hi)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "finite increasing action bounds required");
    }
  return DATAMUNGE_OK;
}

/** @brief Validate a space before an action sampler allocates or advances the random stream. */
static inline datamunge_status datamunge_rl_env_check_sampling_impl(
    datamunge_rl_ActionSpace space) {
  if (space.kind == DATAMUNGE_RL_ACTION_DISCRETE)
    return datamunge_rl_env_check_discrete_impl(space.n, "positive action count required");
  if (space.dim < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "action space geometry");
  return datamunge_rl_env_check_bounds_impl(
      (size_t)space.dim, space.low, space.high, true, "action space geometry");
}

/** @brief Convert one full MT19937-64 word to the native Float32 unit interval.
 *  Round in Float32 before scaling, then keep the upper endpoint open.
 */
static inline float datamunge_rl_env_unit_f32_impl(uint64_t draw) {
  const float unit = (float)draw * 0x1p-64f;
  return unit < 1.f ? unit : 0x1.fffffep-1f;
}

/** @brief Map one raw random word to a validated positive action count. */
static inline int datamunge_rl_env_discrete_action_impl(int count, uint64_t draw) {
  return (int)(draw % (uint64_t)count);
}

/** @brief Sample validated continuous coordinates in order.
 *  The C++ instantiation binds the existing standard library draw directly.
 */
#ifdef __cplusplus
template<class Engine, float (*Draw)(Engine*, float, float)>
#endif
static inline void datamunge_rl_env_sample_continuous_impl(
    datamunge_rl_ActionSpace space,
#ifdef __cplusplus
    Engine* user,
#else
    void* user,
    float (*draw)(void*, float, float),
#endif
    datamunge_vec_f32 continuous) {
#ifdef __cplusplus
  const auto draw = Draw;
#endif
  for (size_t i = 0; i < (size_t)space.dim; ++i) {
    const float lo                       = datamunge_cvec_f32_get(space.low, i);
    const float hi                       = datamunge_cvec_f32_get(space.high, i);
    *datamunge_vec_f32_at(continuous, i) = draw(user, lo, hi);
  }
}

/** @brief Validate one action before a simulation can draw or mutate its state. */
static inline datamunge_status datamunge_rl_env_validate_action_impl(
    datamunge_rl_ActionSpace space,
    datamunge_rl_Action      action) {
  if (space.kind == DATAMUNGE_RL_ACTION_DISCRETE) {
    if (action.discrete < 0 || action.discrete >= space.n || action.continuous.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete action outside space");
    return DATAMUNGE_OK;
  }
  if (action.continuous.size != (size_t)space.dim)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "continuous action dimension");
  for (size_t i = 0; i < action.continuous.size; ++i)
    if (!datamunge_rl_env_finite_impl(datamunge_cvec_f32_get(action.continuous, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite continuous action required");
  return DATAMUNGE_OK;
}

#endif
