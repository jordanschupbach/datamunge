/** @file classic_control.h
 *  @brief Native classic-control environments and shared Float32 simulation kernels. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_CLASSIC_CONTROL_H
#define DATAMUNGE_RL_ENVIRONMENTS_CLASSIC_CONTROL_H

#include <datamunge/rl/environments/interface.h>
#include <math.h>
#include <string.h>

DATAMUNGE_C_BEGIN

/** @brief Select the dynamics and action space of a classic-control environment. */
typedef enum datamunge_rl_ClassicKind {
  DATAMUNGE_RL_CARTPOLE,                /**< Cart and pole with discrete horizontal force. */
  DATAMUNGE_RL_MOUNTAIN_CAR,            /**< Mountain car with three discrete throttles. */
  DATAMUNGE_RL_MOUNTAIN_CAR_CONTINUOUS, /**< Mountain car with continuous throttle. */
  DATAMUNGE_RL_PENDULUM,                /**< Pendulum with one continuous torque. */
  DATAMUNGE_RL_ACROBOT                  /**< Two-link pendulum with discrete elbow torque. */
} datamunge_rl_ClassicKind;

/** @brief Owning native classic-control environment.
 *  @par Example
 *  See datamunge_rl_ClassicControl_create().
 */
typedef struct datamunge_rl_ClassicControl datamunge_rl_ClassicControl;

/** @brief Construct an environment with an independent engine initialized with seed zero.
 *  @param kind Dynamics and action-space variant.
 *  @param max_steps Maximum nonterminal steps, or zero to disable the time limit.
 *  @param out Receives an owned environment on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_ClassicControl* cart = NULL;
 *  if (datamunge_rl_ClassicControl_create(DATAMUNGE_RL_CARTPOLE, 500, &cart) == DATAMUNGE_OK) {
 *    const datamunge_rl_Env env = datamunge_rl_ClassicControl_env(cart);
 *    datamunge_cvec_f32 observation;
 *    datamunge_rl_Env_reset_seeded(env, 17, &observation);
 *    datamunge_rl_ClassicControl_free(cart);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_ClassicControl_create(
    datamunge_rl_ClassicKind      kind,
    int                           max_steps,
    datamunge_rl_ClassicControl** out);

/** @brief Copy an environment, including its physical state, RNG and episode counter.
 *  @param source Environment to copy.
 *  @param out Receives the independent copy on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Call datamunge_rl_ClassicControl_clone() during a rollout to start a second branch
 *  from the same state and random stream.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_ClassicControl_clone(
    const datamunge_rl_ClassicControl* source,
    datamunge_rl_ClassicControl**      out);

/** @brief Release an environment.
 *  @param env Environment to destroy, or NULL.
 *  @par Example
 *  See datamunge_rl_ClassicControl_create().
 */
DATAMUNGE_C_API void datamunge_rl_ClassicControl_free(datamunge_rl_ClassicControl* env);

/** @brief Borrow the environment interface until the owner is destroyed.
 *  Serialize operations on the same environment, including rendering queries.
 *  @param env Owning environment, or NULL for an empty handle.
 *  @return Handle with observations valid until the next mutation and rendering
 *  valid until the next rendering query.
 *  @par Example
 *  See datamunge_rl_ClassicControl_create().
 */
DATAMUNGE_C_API datamunge_rl_Env datamunge_rl_ClassicControl_env(datamunge_rl_ClassicControl* env);

/** @brief Borrow the untransformed physical state in source order.
 *  CartPole uses (x, dx, theta, dtheta). MountainCar uses (x, dx), Pendulum uses
 *  (theta, dtheta) and Acrobot uses (theta1, theta2, dtheta1, dtheta2).
 *  @param env Owning environment.
 *  @return Borrowed fixed-width Float32 view, or empty for NULL.
 *  @par Example
 *  Call datamunge_rl_ClassicControl_state() to inspect the angles directly.
 */
DATAMUNGE_C_API datamunge_cvec_f32
datamunge_rl_ClassicControl_state(const datamunge_rl_ClassicControl* env);

DATAMUNGE_C_END

/** @brief Source-rounded pi, in radians. */
#define DATAMUNGE_RL_CLASSIC_PI 3.14159265358979323846f

/** @brief Clamp in the source comparison order, retaining the chosen endpoint on a tie. */
static inline float datamunge_rl_classic_clamp_impl(float value, float low, float high) {
  const float upper = value < high ? value : high;
  return low < upper ? upper : low;
}

/** @brief Wrap a radian angle into the source principal interval. */
static inline float datamunge_rl_classic_wrap_impl(float angle) {
  const float pi = DATAMUNGE_RL_CLASSIC_PI;
  angle          = fmodf(angle + pi, 2 * pi);
  if (angle < 0)
    angle += 2 * pi;
  return angle - pi;
}

/** @def DATAMUNGE_RL_CLASSIC_DRAW
 *  @brief Invoke the caller's draw function with the requested bounds. */
#ifdef __cplusplus
#define DATAMUNGE_RL_CLASSIC_DRAW(low, high) draw(low, high)
#else
#define DATAMUNGE_RL_CLASSIC_DRAW(low, high) uniform(user, low, high)
#endif

/** @brief Initialize the physical coordinates using the source reset intervals and draw order.
 *  For the two-coordinate models, state points to the position or angle and
 *  velocity points to the second coordinate. The four-coordinate models pass
 *  the whole array in state.
 */
#ifdef __cplusplus
template<class Draw>
static inline void datamunge_rl_classic_reset_impl(
    datamunge_rl_ClassicKind kind,
    float*                   state,
    float*                   velocity,
    Draw                     draw) {
#else
static inline void datamunge_rl_classic_reset_impl(
    datamunge_rl_ClassicKind kind,
    float*                   state,
    float*                   velocity,
    float (*uniform)(void*, float, float),
    void* user) {
#endif
  switch (kind) {
    case DATAMUNGE_RL_CARTPOLE:
      for (int i = 0; i < 4; ++i)
        state[i] = DATAMUNGE_RL_CLASSIC_DRAW(-.05f, .05f);
      break;
    case DATAMUNGE_RL_ACROBOT:
      for (int i = 0; i < 4; ++i)
        state[i] = DATAMUNGE_RL_CLASSIC_DRAW(-.1f, .1f);
      break;
    case DATAMUNGE_RL_PENDULUM:
      *state    = DATAMUNGE_RL_CLASSIC_DRAW(-DATAMUNGE_RL_CLASSIC_PI, DATAMUNGE_RL_CLASSIC_PI);
      *velocity = DATAMUNGE_RL_CLASSIC_DRAW(-1.f, 1.f);
      break;
    case DATAMUNGE_RL_MOUNTAIN_CAR:
    case DATAMUNGE_RL_MOUNTAIN_CAR_CONTINUOUS:
      *state    = DATAMUNGE_RL_CLASSIC_DRAW(-.6f, -.4f);
      *velocity = 0.f;
      break;
  }
}
#undef DATAMUNGE_RL_CLASSIC_DRAW

/** @brief Apply one CartPole Euler step and report whether the new pose is terminal. */
static inline bool datamunge_rl_cartpole_step_impl(float s[4], int action) {
  const float gravity = 9.8f, masscart = 1.f, masspole = .1f, total_mass = masscart + masspole,
              length = .5f, polemass_length = masspole * length, force_mag = 10.f, tau = .02f;
  const float theta = s[2], theta_dot = s[3];
  const float force    = action == 1 ? force_mag : -force_mag;
  const float costheta = cosf(theta), sintheta = sinf(theta);
  const float temp     = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
  const float thetaacc = (gravity * sintheta - costheta * temp) /
                         (length * (4.f / 3.f - masspole * costheta * costheta / total_mass));
  const float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
  s[0] += tau * s[1];
  s[1] += tau * xacc;
  s[2] += tau * theta_dot;
  s[3] += tau * thetaacc;
  return fabsf(s[0]) > 2.4f || fabsf(s[2]) > 12 * 2 * DATAMUNGE_RL_CLASSIC_PI / 360;
}

/** @brief Apply the shared MountainCar integration and enforce the left wall. */
static inline void
datamunge_rl_mountain_car_integrate_impl(float* position, float* velocity, float force) {
  *velocity = datamunge_rl_classic_clamp_impl(
      *velocity + force + cosf(3 * *position) * -0.0025f, -.07f, .07f);
  *position = datamunge_rl_classic_clamp_impl(*position + *velocity, -1.2f, .6f);
  if (*position <= -1.2f && *velocity < 0)
    *velocity = 0;
}

/** @brief Physics result before the caller counts a time-limit step. */
typedef struct datamunge_rl_ClassicOutcome {
  float reward;     /**< Immediate reward. */
  bool  terminated; /**< Whether the physics reached a terminal state. */
} datamunge_rl_ClassicOutcome;

/** @brief Apply a discrete MountainCar action with its source reward and goal. */
static inline datamunge_rl_ClassicOutcome
datamunge_rl_mountain_car_step_impl(float* position, float* velocity, int action) {
  datamunge_rl_mountain_car_integrate_impl(position, velocity, (action - 1) * .001f);
  const datamunge_rl_ClassicOutcome outcome = {-1.f, *position >= .5f};
  return outcome;
}

/** @brief Apply continuous MountainCar throttle and its source action cost. */
static inline datamunge_rl_ClassicOutcome
datamunge_rl_mountain_car_continuous_step_impl(float* position, float* velocity, float action) {
  const float throttle = datamunge_rl_classic_clamp_impl(action, -1.f, 1.f);
  datamunge_rl_mountain_car_integrate_impl(position, velocity, throttle * .0015f);
  const bool                        terminated = *position >= .45f;
  const datamunge_rl_ClassicOutcome outcome    = {
      -.1f * throttle * throttle + (terminated ? 100.f : 0.f), terminated};
  return outcome;
}

/** @brief Apply Pendulum torque, returning the reward at the pre-step state. */
static inline float datamunge_rl_pendulum_step_impl(float* theta, float* velocity, float action) {
  const float g = 10.f, m = 1.f, l = 1.f, dt = .05f, max_speed = 8.f, max_torque = 2.f;
  const float u       = datamunge_rl_classic_clamp_impl(action, -max_torque, max_torque);
  const float wrapped = datamunge_rl_classic_wrap_impl(*theta);
  const float cost    = wrapped * wrapped + .1f * *velocity * *velocity + .001f * u * u;
  *velocity           = datamunge_rl_classic_clamp_impl(
      *velocity + (3 * g / (2 * l) * sinf(*theta) + 3.f / (m * l * l) * u) * dt,
      -max_speed,
      max_speed);
  *theta += *velocity * dt;
  return -cost;
}

/** @brief Pack Pendulum's direction and angular velocity. */
static inline void datamunge_rl_pendulum_observe_impl(float theta, float velocity, float out[3]) {
  out[0] = cosf(theta);
  out[1] = sinf(theta);
  out[2] = velocity;
}

/** @brief Evaluate the four Acrobot derivatives with source link and mass constants. */
static inline void datamunge_rl_acrobot_derivs_impl(const float s[4], float torque, float out[4]) {
  const float pi = DATAMUNGE_RL_CLASSIC_PI;
  const float m1 = 1, m2 = 1, l1 = 1, lc1 = .5f, lc2 = .5f, I1 = 1, I2 = 1, g = 9.8f;
  const float t1 = s[0], t2 = s[1], dt1 = s[2], dt2 = s[3];
  const float d1 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2 * l1 * lc2 * cosf(t2)) + I1 + I2;
  const float d2 = m2 * (lc2 * lc2 + l1 * lc2 * cosf(t2)) + I2;
  const float phi2 = m2 * lc2 * g * cosf(t1 + t2 - pi / 2);
  const float phi1 = -m2 * l1 * lc2 * dt2 * dt2 * sinf(t2) -
                     2 * m2 * l1 * lc2 * dt2 * dt1 * sinf(t2) +
                     (m1 * lc1 + m2 * l1) * g * cosf(t1 - pi / 2) + phi2;
  const float ddt2 = (torque + d2 / d1 * phi1 - m2 * l1 * lc2 * dt1 * dt1 * sinf(t2) - phi2) /
                     (m2 * lc2 * lc2 + I2 - d2 * d2 / d1);
  const float ddt1 = -(d2 * ddt2 + phi1) / d1;
  out[0]           = dt1;
  out[1]           = dt2;
  out[2]           = ddt1;
  out[3]           = ddt2;
}

/** @brief Form one Runge-Kutta stage without overwriting its initial state. */
static inline void
datamunge_rl_acrobot_stage_impl(const float s[4], float factor, const float k[4], float out[4]) {
  for (int i = 0; i < 4; ++i)
    out[i] = s[i] + factor * k[i];
}

/** @brief Return Acrobot's tip height in source link-length units. */
static inline float datamunge_rl_acrobot_height_impl(const float s[4]) {
  return -cosf(s[0]) - cosf(s[1] + s[0]);
}

/** @brief Apply the source RK4 step, angle wrapping and velocity caps. */
static inline bool datamunge_rl_acrobot_step_impl(float s[4], int action) {
  const float dt = .2f, pi = DATAMUNGE_RL_CLASSIC_PI, torque = (float)(action - 1);
  float       k1[4], k2[4], k3[4], k4[4], stage[4];
  datamunge_rl_acrobot_derivs_impl(s, torque, k1);
  datamunge_rl_acrobot_stage_impl(s, dt / 2, k1, stage);
  datamunge_rl_acrobot_derivs_impl(stage, torque, k2);
  datamunge_rl_acrobot_stage_impl(s, dt / 2, k2, stage);
  datamunge_rl_acrobot_derivs_impl(stage, torque, k3);
  datamunge_rl_acrobot_stage_impl(s, dt, k3, stage);
  datamunge_rl_acrobot_derivs_impl(stage, torque, k4);
  for (int i = 0; i < 4; ++i)
    s[i] += dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  s[0] = datamunge_rl_classic_wrap_impl(s[0]);
  s[1] = datamunge_rl_classic_wrap_impl(s[1]);
  s[2] = datamunge_rl_classic_clamp_impl(s[2], -4 * pi, 4 * pi);
  s[3] = datamunge_rl_classic_clamp_impl(s[3], -9 * pi, 9 * pi);
  return datamunge_rl_acrobot_height_impl(s) > 1.f;
}

/** @brief Pack both Acrobot link directions and angular velocities. */
static inline void datamunge_rl_acrobot_observe_impl(const float s[4], float out[6]) {
  out[0] = cosf(s[0]);
  out[1] = sinf(s[0]);
  out[2] = cosf(s[1]);
  out[3] = sinf(s[1]);
  out[4] = s[2];
  out[5] = s[3];
}

/** @brief Bytes in the CartPole ASCII rendering, including newlines. */
#define DATAMUNGE_RL_CARTPOLE_RENDER_SIZE 84
/** @brief Bytes in the Pendulum ASCII rendering, including newlines. */
#define DATAMUNGE_RL_PENDULUM_RENDER_SIZE 90

/** @brief Write the two 41-column CartPole rows and their newlines. */
static inline void datamunge_rl_cartpole_render_impl(const float s[4], char* out) {
  memset(out, ' ', 41);
  memset(out + 42, '-', 41);
  out[41] = out[83] = '\n';
  const int cart    = (int)datamunge_rl_classic_clamp_impl(roundf(20 + s[0] / 2.4f * 20), 0, 40);
  const int tip     = (int)datamunge_rl_classic_clamp_impl(roundf(cart + sinf(s[2]) * 20), 0, 40);
  out[42 + cart]    = '=';
  out[tip]          = '|';
}

/** @brief Write nine Pendulum rows with the hinge and rod in the original order. */
static inline void datamunge_rl_pendulum_render_impl(float theta, char* out) {
  memset(out, ' ', DATAMUNGE_RL_PENDULUM_RENDER_SIZE);
  for (int row = 0; row < 9; ++row)
    out[row * 10 + 9] = '\n';
  out[44] = 'o';
  for (int k = 1; k <= 4; ++k) {
    const float row = roundf(4 - k * cosf(theta)), column = roundf(4 + k * sinf(theta));
    if (row >= 0 && row < 9 && column >= 0 && column < 9)
      out[(int)row * 10 + (int)column] = '#';
  }
}

#endif
