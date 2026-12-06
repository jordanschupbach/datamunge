/** @file corridor.h
 *  @brief Native seeded slipping corridor with separate terminal and time-limit outcomes. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_CORRIDOR_H
#define DATAMUNGE_RL_ENVIRONMENTS_CORRIDOR_H

#include <datamunge/rl/environments/interface.h>

DATAMUNGE_C_BEGIN

/** @brief Owning native slipping corridor.
 *  @par Example
 *  See datamunge_rl_Corridor_create().
 */
typedef struct datamunge_rl_Corridor datamunge_rl_Corridor;

/** @brief Construct a corridor with an independent RNG, initialized with seed zero.
 *  @param length Number of cells, including both endpoints, in [3,1000000].
 *  @param max_steps Maximum counted nonterminal steps per episode. Zero disables the limit.
 *  @param out Receives the corridor on success. Release it with datamunge_rl_Corridor_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_Corridor* corridor = NULL;
 *  if (datamunge_rl_Corridor_create(7, 20, &corridor) == DATAMUNGE_OK) {
 *    datamunge_cvec_f32 first;
 *    datamunge_rl_Env_reset_seeded(datamunge_rl_Corridor_env(corridor), 1, &first);
 *    // first.data[0] is 3
 *    datamunge_rl_Corridor_free(corridor);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Corridor_create(int length, int max_steps, datamunge_rl_Corridor** out);

/** @brief Copy the current corridor, including its engine and episode state.
 *  @param source Corridor to copy.
 *  @param out Receives the independent copy on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Call datamunge_rl_Corridor_clone() during a rollout and release the copy with
 *  datamunge_rl_Corridor_free().
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Corridor_clone(const datamunge_rl_Corridor* source, datamunge_rl_Corridor** out);

/** @brief Release a native corridor and any storage it owns.
 *  @param corridor Corridor to destroy, or NULL.
 *  @par Example
 *  See datamunge_rl_Corridor_create().
 */
DATAMUNGE_C_API void datamunge_rl_Corridor_free(datamunge_rl_Corridor* corridor);

/** @brief Borrow the corridor's environment interface.
 *  The caller serializes operations on the same corridor. Reset begins at the middle cell. Action
 * zero moves left and action one moves right, reversed on a Float32 draw above .8. Each step draws
 * one MT19937-64 word. The native Float32 draw scales the full word and clamps a rounded 1 to just
 * below 1. The left and right endpoints end the episode with rewards -1 and +1, respectively.
 *  @param corridor Owning corridor, or NULL to obtain an empty handle.
 *  @return Borrowed interface, with observations valid until the next mutation.
 *  @par Example
 *  See datamunge_rl_Corridor_create().
 */
DATAMUNGE_C_API datamunge_rl_Env datamunge_rl_Corridor_env(datamunge_rl_Corridor* corridor);

DATAMUNGE_C_END

/** @brief Shared corridor transition before packing the owning language's observation. */
typedef struct datamunge_rl_CorridorTransition {
  int   position;   /**< Successor cell. */
  float reward;     /**< Endpoint reward or zero. */
  bool  terminated; /**< Whether the successor is an endpoint. */
} datamunge_rl_CorridorTransition;

/** @brief Validate the source corridor dimensions. */
static inline datamunge_status datamunge_rl_corridor_check_length_impl(int length) {
  if (length < 3 || length > 1000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "corridor length3..1000000 required");
  return DATAMUNGE_OK;
}

/** @brief Return the left/right action descriptor. */
static inline datamunge_rl_ActionSpace datamunge_rl_corridor_actions_impl(void) {
  const datamunge_rl_ActionSpace space = {
      DATAMUNGE_RL_ACTION_DISCRETE, 2, 0, {NULL, 0, 1}, {NULL, 0, 1}};
  return space;
}

/** @brief Check the action and endpoint guard in source order, before the random draw. */
static inline datamunge_status
datamunge_rl_corridor_check_step_impl(int length, int position, datamunge_rl_Action action) {
  DATAMUNGE_TRY(
      datamunge_rl_env_validate_action_impl(datamunge_rl_corridor_actions_impl(), action));
  if (position <= 0 || position >= length - 1)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "reset corridor after termination");
  return DATAMUNGE_OK;
}

/** @brief Return the source reset cell. */
static inline int datamunge_rl_corridor_start_impl(int length) {
  return length / 2;
}

/** @brief Apply a validated move using the caller's next unit variate. */
static inline datamunge_rl_CorridorTransition
datamunge_rl_corridor_step_impl(int length, int position, int action, float unit) {
  int direction = action == 1 ? 1 : -1;
  if (unit > 0.8f)
    direction = -direction;
  const int   next   = position + direction;
  const float reward = next == length - 1 ? 1.f : (next == 0 ? -1.f : 0.f);
  const datamunge_rl_CorridorTransition result = {next, reward, next == 0 || next == length - 1};
  return result;
}

/** @brief Mark the endpoints and agent in a corridor buffer already filled with open cells. */
static inline void datamunge_rl_corridor_mark_impl(int length, int position, char* out) {
  out[0]          = 'x';
  out[length - 1] = 'G';
  out[position]   = 'A';
}

#endif
