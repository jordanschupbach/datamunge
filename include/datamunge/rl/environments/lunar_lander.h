/** @file lunar_lander.h
 *  @brief Native point-mass lunar landing with source Float32 dynamics. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_LUNAR_LANDER_H
#define DATAMUNGE_RL_ENVIRONMENTS_LUNAR_LANDER_H

#include <datamunge/rl/environments/interface.h>
#include <string.h>

DATAMUNGE_C_BEGIN

/** @brief Owning native point-mass landing simulation.
 *  @par Example
 *  See datamunge_rl_LunarLander_create().
 */
typedef struct datamunge_rl_LunarLander datamunge_rl_LunarLander;

/** @brief Physical state and persistent touchdown flags.
 *  @par Example
 *  See datamunge_rl_LunarLander_state().
 */
typedef struct datamunge_rl_LunarLanderState {
  float x;                /**< Horizontal position. */
  float y;                /**< Height above ground. */
  float vx;               /**< Horizontal velocity. */
  float vy;               /**< Vertical velocity. */
  float angle;            /**< Orientation in radians. */
  float angular_velocity; /**< Angular velocity in radians per source time unit. */
  bool  landed;           /**< A gentle touchdown on the pad occurred. */
  bool  crashed;          /**< An unsafe touchdown or departure from the flight bounds occurred. */
} datamunge_rl_LunarLanderState;

/** @brief Construct a native lander with an independent engine initialized to seed zero.
 *  @param max_steps Maximum nonterminal steps, or zero to disable the time limit.
 *  @param out Receives the lander on success. Release it with datamunge_rl_LunarLander_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_LunarLander* lander = NULL;
 *  if (datamunge_rl_LunarLander_create(1000, &lander) == DATAMUNGE_OK) {
 *    datamunge_cvec_f32 first;
 *    datamunge_rl_Env_reset_seeded(datamunge_rl_LunarLander_env(lander), 3, &first);
 *    // first.size is 8 and first.data[1] is 1.4f
 *    datamunge_rl_LunarLander_free(lander);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_LunarLander_create(int max_steps, datamunge_rl_LunarLander** out);

/** @brief Copy the current lander, including its engine and episode state.
 *  @param source LunarLander to copy.
 *  @param out Receives the independent copy on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Call datamunge_rl_LunarLander_clone() during a rollout and release the copy with
 *  datamunge_rl_LunarLander_free().
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_LunarLander_clone(
    const datamunge_rl_LunarLander* source,
    datamunge_rl_LunarLander**      out);

/** @brief Release a native lander.
 *  @param lander Lander to destroy, or NULL.
 *  @par Example
 *  See datamunge_rl_LunarLander_create().
 */
DATAMUNGE_C_API void datamunge_rl_LunarLander_free(datamunge_rl_LunarLander* lander);

/** @brief Borrow the lander environment.
 *  The caller serializes operations on the same lander. Observations are x, y, vx, vy, angle,
 * angular velocity and two identical ground-contact flags. Discrete actions are no-op, left, main
 * and right. Reset consumes four Float32 uniform draws in x, vx, vy, angle order. Flight uses
 * semi-implicit Euler.
 *  @param lander Owning lander, or NULL to obtain an empty handle.
 *  @return Borrowed interface, with observations valid until the next mutation.
 *  @par Example
 *  See datamunge_rl_LunarLander_create().
 */
DATAMUNGE_C_API datamunge_rl_Env datamunge_rl_LunarLander_env(datamunge_rl_LunarLander* lander);

/** @brief Copy the lander's physical state and last action.
 *  @param lander Owning lander.
 *  @param state Receives the six physical coordinates and touchdown flags.
 *  @param last_action Optional output for the most recently applied action, zero after reset.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Outputs are unchanged on failure.
 *  @par Example
 *  After creating a lander, call `datamunge_rl_LunarLander_state(lander, &state, NULL)`.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_LunarLander_state(
    const datamunge_rl_LunarLander* lander,
    datamunge_rl_LunarLanderState*  state,
    int*                            last_action);

DATAMUNGE_C_END

/** @brief Number of Float32 coordinates in an observation. */
#define DATAMUNGE_RL_LUNAR_OBS_SIZE 8
/** @brief Bytes in the fixed ASCII rendering, including row newlines. */
#define DATAMUNGE_RL_LUNAR_RENDER_SIZE (11 * 22)

/** @brief Shared reward and terminal flag before the caller counts a time-limit check. */
typedef struct datamunge_rl_LunarOutcome {
  float reward;     /**< Source potential difference, fuel cost and terminal bonus or penalty. */
  bool  terminated; /**< Whether the lander has landed or crashed. */
} datamunge_rl_LunarOutcome;

/** @brief Return the no-op and three-thruster action descriptor. */
static inline datamunge_rl_ActionSpace datamunge_rl_lunar_actions_impl(void) {
  const datamunge_rl_ActionSpace space = {
      DATAMUNGE_RL_ACTION_DISCRETE, 4, 0, {NULL, 0, 1}, {NULL, 0, 1}};
  return space;
}

/** @brief Reset the flight state using the source order of random draws. */
#ifdef __cplusplus
template<class State, class Engine, class Draw>
static inline void datamunge_rl_lunar_reset_impl(State* state, Engine* user, Draw draw) {
#else
static inline void datamunge_rl_lunar_reset_impl(
    datamunge_rl_LunarLanderState* state,
    void*                          user,
    float (*draw)(void*, float, float)) {
#endif
  state->x                = draw(user, -0.3f, 0.3f);
  state->y                = 1.4f;
  state->vx               = draw(user, -0.3f, 0.3f);
  state->vy               = draw(user, -0.3f, 0.f);
  state->angle            = draw(user, -0.2f, 0.2f);
  state->angular_velocity = 0.f;
  state->landed           = false;
  state->crashed          = false;
}

/** @brief Return the distance, speed and upright potential in source Float32 order. */
#ifdef __cplusplus
template<class State>
static inline float datamunge_rl_lunar_shaping_impl(const State* state) {
#else
static inline float datamunge_rl_lunar_shaping_impl(const datamunge_rl_LunarLanderState* state) {
#endif
  return -100.f * sqrtf(state->x * state->x + state->y * state->y) -
         100.f * sqrtf(state->vx * state->vx + state->vy * state->vy) - 100.f * fabsf(state->angle);
}

/** @brief Apply a validated action, update flight and collision state, and return the shaped
 * reward. */
#ifdef __cplusplus
template<class State>
static inline datamunge_rl_LunarOutcome
datamunge_rl_lunar_step_impl(State* state, int action, float* previous_shaping) {
#else
static inline datamunge_rl_LunarOutcome datamunge_rl_lunar_step_impl(
    datamunge_rl_LunarLanderState* state,
    int                            action,
    float*                         previous_shaping) {
#endif
  const float dt = 0.02f, gravity = 1.6f, main_thrust = 4.f, side_thrust = 0.4f, side_torque = 3.f,
              pad_half_width = 0.25f;
  float fx = 0, fy = -gravity, torque = 0, fuel = 0;
  if (action == 2) {
    fx += -sinf(state->angle) * main_thrust;
    fy += cosf(state->angle) * main_thrust;
    fuel = 0.3f;
  } else if (action == 1 || action == 3) {
    const float direction = action == 1 ? 1.f : -1.f;
    fx += direction * cosf(state->angle) * side_thrust;
    fy += direction * sinf(state->angle) * side_thrust;
    torque += direction * side_torque;
    fuel = 0.03f;
  }
  state->vx += fx * dt;
  state->vy += fy * dt;
  state->angular_velocity += torque * dt;
  state->x += state->vx * dt;
  state->y += state->vy * dt;
  state->angle += state->angular_velocity * dt;

  if (state->y <= 0.f) {
    state->y = 0.f;
    const bool gentle =
        fabsf(state->vy) < 0.5f && fabsf(state->vx) < 0.5f && fabsf(state->angle) < 0.3f;
    if (gentle && fabsf(state->x) <= pad_half_width)
      state->landed = true;
    else
      state->crashed = true;
    state->vx = state->vy = state->angular_velocity = 0;
  }
  if (fabsf(state->x) > 1.f || state->y > 2.f)
    state->crashed = true;

  const float shaping = datamunge_rl_lunar_shaping_impl(state);
  float       reward  = shaping - *previous_shaping - fuel;
  *previous_shaping   = shaping;
  if (state->landed)
    reward += 100.f;
  if (state->crashed)
    reward -= 100.f;
  const datamunge_rl_LunarOutcome result = {reward, state->landed || state->crashed};
  return result;
}

/** @brief Pack the six physical coordinates and two contact flags into an eight-value buffer. */
#ifdef __cplusplus
template<class State>
static inline void datamunge_rl_lunar_observe_impl(const State* state, float* out) {
#else
static inline void datamunge_rl_lunar_observe_impl(
    const datamunge_rl_LunarLanderState* state,
    float*                               out) {
#endif
  out[0] = state->x;
  out[1] = state->y;
  out[2] = state->vx;
  out[3] = state->vy;
  out[4] = state->angle;
  out[5] = state->angular_velocity;
  out[6] = out[7] = state->y <= 0.f ? 1.f : 0.f;
}

/** @brief Write the 21-column, 11-row ASCII view, with a newline after each row. */
#ifdef __cplusplus
template<class State>
static inline void datamunge_rl_lunar_render_impl(const State* state, char* out) {
#else
static inline void datamunge_rl_lunar_render_impl(
    const datamunge_rl_LunarLanderState* state,
    char*                                out) {
#endif
  memset(out, ' ', DATAMUNGE_RL_LUNAR_RENDER_SIZE);
  for (int row = 0; row < 11; ++row)
    out[row * 22 + 21] = '\n';
  for (int column = 0; column < 21; ++column)
    out[10 * 22 + column] = column >= 8 && column <= 12 ? '=' : '_';
  const float column = roundf(10 + state->x * 10);
  const float row    = roundf(9 - state->y / 1.5f * 9);
  if (column >= 0 && column < 21 && row >= 0 && row < 11)
    out[(int)row * 22 + (int)column] = state->crashed ? '*' : 'V';
}

#endif
