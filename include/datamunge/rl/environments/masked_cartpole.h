/** @file masked_cartpole.h
 *  @brief Native MaskedCartPole environment and observation transform. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_MASKED_CARTPOLE_H
#define DATAMUNGE_RL_ENVIRONMENTS_MASKED_CARTPOLE_H

#include <datamunge/rl/environments/interface.h>

DATAMUNGE_C_BEGIN

/** @brief Own the dynamics and the two-coordinate observation backing store.
 *  @par Example
 *  See datamunge_rl_MaskedCartPole_create().
 */
typedef struct datamunge_rl_MaskedCartPole datamunge_rl_MaskedCartPole;

/** @brief Construct the source environment with its 500-step time limit and seed zero.
 *  @param out Receives the owned environment on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_MaskedCartPole* env = NULL;
 *  if (datamunge_rl_MaskedCartPole_create(&env) == DATAMUNGE_OK) {
 *    datamunge_cvec_f32 row;
 *    datamunge_rl_Env_reset_seeded(datamunge_rl_MaskedCartPole_env(env), 17, &row);
 *    datamunge_rl_MaskedCartPole_free(env);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_MaskedCartPole_create(datamunge_rl_MaskedCartPole** out);

/** @brief Copy the physical state, time-limit counter and random stream.
 *  @param source Environment to copy.
 *  @param out Receives an independent copy on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Clone an environment after a rollout prefix to evaluate two possible actions.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_MaskedCartPole_clone(
    const datamunge_rl_MaskedCartPole* source,
    datamunge_rl_MaskedCartPole**      out);

/** @brief Release the environment and all owned storage.
 *  @param env Owner to release, or NULL.
 *  @par Example
 *  See datamunge_rl_MaskedCartPole_create().
 */
DATAMUNGE_C_API void datamunge_rl_MaskedCartPole_free(datamunge_rl_MaskedCartPole* env);

/** @brief Borrow the common environment interface.
 *  @param env Owning environment, or NULL for an empty handle.
 *  @return Handle valid while the owner lives. Observations last until the next reset or step.
 *  @par Example
 *  See datamunge_rl_MaskedCartPole_create().
 */
DATAMUNGE_C_API datamunge_rl_Env datamunge_rl_MaskedCartPole_env(datamunge_rl_MaskedCartPole* env);

/** @brief Select position and pole angle from a four-coordinate CartPole observation.
 *  @param source Borrowed 4-coordinate observation, which may be strided.
 *  @param out Writable contiguous storage for two floats. May start at source.data for a
 *  contiguous observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On failure the output is untouched.
 *  @par Example
 *  Transform a source reset row with `datamunge_rl_masked_cartpole_observe(row, coordinates)`.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_masked_cartpole_observe(datamunge_cvec_f32 source, float out[2]);

DATAMUNGE_C_END

/** @brief Select position and pole angle from a four-coordinate CartPole observation.
 *  The caller supplies a valid source row and two writable floats.
 */
static inline void datamunge_rl_masked_cartpole_observe_impl(
    datamunge_cvec_f32 source,
    float              out[2]) {
  out[0] = datamunge_cvec_f32_get(source, 0);
  out[1] = datamunge_cvec_f32_get(source, 2);
}

#endif
