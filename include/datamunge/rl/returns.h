/** @file returns.h
 *  @brief Source-order Float32 returns and generalized advantage estimates. */
#ifndef DATAMUNGE_RL_RETURNS_H
#define DATAMUNGE_RL_RETURNS_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Validate finite rewards, binary terminal flags and their discount.
 *  @param rewards At most 16 million Float32 rewards, possibly empty.
 *  @param done Aligned terminal flags, either zero or one.
 *  @param gamma Finite discount in [0, 1].
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_rl_discounted_returns().
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_returns_trajectory(datamunge_cvec_f32 rewards, datamunge_cvec_f32 done, float gamma);

/** @brief Run the backward, source-order Float32 discounted return recurrence.
 *  @param rewards Finite rewards.
 *  @param done Aligned terminal flags. A time-limit truncation uses zero.
 *  @param gamma Finite discount in [0, 1].
 *  @param bootstrap Finite final-step bootstrap.
 *  @param returns Writable aligned view, disjoint from inputs.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error the output is unchanged.
 *  @par Example
 *  @code{.c}
 *  const float r[] = {1, 2}, done[] = {0, 1};
 *  float returns[2];
 *  datamunge_rl_discounted_returns(datamunge_cvec_f32_of(r, 2),
 *      datamunge_cvec_f32_of(done, 2), .5f, 0, datamunge_vec_f32_of(returns, 2));
 *  // returns = {2, 2}
 *  @endcode
 *  @par References
 *  Sutton and Barto (2018), Chapter 13. http://incompleteideas.net/book/the-book-2nd.html
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_discounted_returns(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    float              gamma,
    float              bootstrap,
    datamunge_vec_f32  returns);

/** @brief Run the backward, source-order Float32 GAE and return-target recurrences.
 *  @param rewards Finite rewards.
 *  @param values Aligned finite pre-action values.
 *  @param done Aligned terminal flags. A time-limit truncation uses zero.
 *  @param bootstrap Finite final-step bootstrap.
 *  @param gamma Finite discount in [0, 1].
 *  @param lambda Finite trace decay in [0, 1].
 *  @param advantages Writable aligned view, disjoint from inputs and targets.
 *  @param targets Writable aligned view, disjoint from inputs and advantages.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error outputs are unchanged.
 *  @par Example
 *  @code{.c}
 *  const float r = 2, v = 1, done = 1;
 *  float a, t;
 *  datamunge_rl_gae(datamunge_cvec_f32_of(&r, 1), datamunge_cvec_f32_of(&v, 1),
 *      datamunge_cvec_f32_of(&done, 1), 0, .9f, .95f,
 *      datamunge_vec_f32_of(&a, 1), datamunge_vec_f32_of(&t, 1));
 *  // a = 1, t = 2
 *  @endcode
 *  @par References
 *  Schulman et al. (2016), Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_gae(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 done,
    float              bootstrap,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets);

/** @brief A borrowed batch of consecutive steps in one environment. */
typedef struct datamunge_rl_RolloutBatch {
  const void* data; /**< First step, using the caller's element representation. */
  size_t      size; /**< Number of steps, including any empty observation rows. */
} datamunge_rl_RolloutBatch;

/** @brief Get the steps stored for the indexed environment. */
typedef datamunge_rl_RolloutBatch (*datamunge_rl_RolloutRead)(void* user, size_t environment);

/** @brief Copy one nonempty batch at its env-major offset in the output. */
typedef datamunge_status (
    *datamunge_rl_RolloutAppend)(void* user, datamunge_rl_RolloutBatch batch, size_t offset);

/** @brief Concatenate ragged environment batches in increasing environment order.
 *  The callbacks share an element representation, such as int32_t actions or
 *  datamunge_cvec_f32 observation rows. Empty batches do not call the append callback.
 *  @param environments Number of stored environment batches.
 *  @param read Read one batch by environment index.
 *  @param append Copy the batch to the output at the supplied step offset.
 *  @param user Borrowed context passed to both callbacks.
 *  @return DATAMUNGE_OK, a callback failure, an invalid batch or an offset overflow.
 *          Batches appended before an error remain in the output.
 *  @par Example
 *  @code{.c}
 *  static datamunge_rl_RolloutBatch read_actions(void* user, size_t env) {
 *    static const int32_t actions[] = {1, 2, 3};
 *    (void)user;
 *    if (env == 0) return (datamunge_rl_RolloutBatch){actions, 2};
 *    return (datamunge_rl_RolloutBatch){actions + 2, 1};
 *  }
 *  static datamunge_status append_actions(void* user, datamunge_rl_RolloutBatch batch,
 *                                         size_t offset) {
 *    int32_t* out = user;
 *    const int32_t* data = batch.data;
 *    for (size_t i = 0; i < batch.size; ++i) out[offset + i] = data[i];
 *    return DATAMUNGE_OK;
 *  }
 *  // In the caller
 *  int32_t out[3];
 *  datamunge_rl_rollout_flatten(2, read_actions, append_actions, out);
 *  // out = {1, 2, 3}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_rollout_flatten(
    size_t                     environments,
    datamunge_rl_RolloutRead   read,
    datamunge_rl_RolloutAppend append,
    void*                      user);

DATAMUNGE_C_END

/** @brief Test a finite Float32 value with either language's math header. */
static inline bool datamunge_rl_returns_finite_impl(float x) {
#ifdef __cplusplus
  return std::isfinite(x);
#else
  return isfinite(x);
#endif
}

/** @brief Validate trajectory shape before inspecting samples in source order. */
static inline datamunge_status datamunge_rl_returns_check_trajectory_impl(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    float              gamma,
    bool               valid_buffers) {
  if (rewards.size != done.size || rewards.size > 16000000 || !valid_buffers ||
      !datamunge_rl_returns_finite_impl(gamma) || gamma < 0 || gamma > 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "aligned bounded rewards/terminality and discount in[0,1] required");
  for (size_t i = 0; i < rewards.size; ++i) {
    const float d = datamunge_cvec_f32_get(done, i);
    if (!datamunge_rl_returns_finite_impl(datamunge_cvec_f32_get(rewards, i)) || (d != 0 && d != 1))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "finite rewards and binary terminal flags required");
  }
  return DATAMUNGE_OK;
}

/** @brief Validate the final-step bootstrap for discounted returns. */
static inline datamunge_status datamunge_rl_returns_check_bootstrap_impl(float bootstrap) {
  if (!datamunge_rl_returns_finite_impl(bootstrap))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite bootstrap required");
  return DATAMUNGE_OK;
}

/** @brief Validate the remaining GAE inputs before callers prepare output storage. */
static inline datamunge_status datamunge_rl_returns_check_gae_impl(
    size_t             count,
    datamunge_cvec_f32 values,
    float              bootstrap,
    float              lambda,
    bool               valid_buffers) {
  if (values.size != count || !datamunge_rl_returns_finite_impl(bootstrap) ||
      !datamunge_rl_returns_finite_impl(lambda) || lambda < 0 || lambda > 1 || !valid_buffers)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "aligned finite GAE values and distinct output vectors required");
  bool finite = true;
  for (size_t i = 0; i < count; ++i)
    finite &= datamunge_rl_returns_finite_impl(datamunge_cvec_f32_get(values, i));
  if (!finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite GAE values required");
  return DATAMUNGE_OK;
}

/** @brief Write the discounted returns of a validated trajectory in reverse time. */
static inline void datamunge_rl_returns_discounted_scan_impl(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    float              gamma,
    float              next,
    datamunge_vec_f32  returns) {
  for (int t = (int)rewards.size - 1; t >= 0; --t) {
    next =
        datamunge_cvec_f32_get(rewards, t) + gamma * (1 - datamunge_cvec_f32_get(done, t)) * next;
    *datamunge_vec_f32_at(returns, t) = next;
  }
}

/** @brief Write advantages and targets of a validated trajectory in reverse time. */
static inline void datamunge_rl_returns_gae_scan_impl(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 done,
    float              bootstrap,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets) {
  const int count     = (int)rewards.size;
  float     advantage = 0;
  for (int t = count - 1; t >= 0; --t) {
    const float next  = t + 1 < count ? datamunge_cvec_f32_get(values, t + 1) : bootstrap;
    const float value = datamunge_cvec_f32_get(values, t);
    const float mask  = 1 - datamunge_cvec_f32_get(done, t);
    const float delta = datamunge_cvec_f32_get(rewards, t) + gamma * mask * next - value;
    advantage         = delta + gamma * lambda * mask * advantage;
    *datamunge_vec_f32_at(advantages, t) = advantage;
    *datamunge_vec_f32_at(targets, t)    = advantage + value;
  }
}

/** @brief Visit nonempty rollout batches in environment order with checked output offsets. */
static inline datamunge_status datamunge_rl_returns_rollout_flatten_impl(
    size_t                     environments,
    datamunge_rl_RolloutRead   read,
    datamunge_rl_RolloutAppend append,
    void*                      user) {
  size_t offset = 0;
  for (size_t i = 0; i < environments; ++i) {
    const datamunge_rl_RolloutBatch batch = read(user, i);
    if (batch.size == 0)
      continue;
    if (!batch.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing rollout batch data");
    if (batch.size > SIZE_MAX - offset)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rollout flatten size overflow");
    DATAMUNGE_TRY(append(user, batch, offset));
    offset += batch.size;
  }
  return DATAMUNGE_OK;
}

#endif
