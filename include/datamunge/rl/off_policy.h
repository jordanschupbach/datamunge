/** @file off_policy.h
 *  @brief Native source-rounded Retrace and V-trace target calculations. */
#ifndef DATAMUNGE_RL_OFF_POLICY_H
#define DATAMUNGE_RL_OFF_POLICY_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Compute clipped-importance Retrace targets for one trajectory.
 *  @param rewards T finite rewards, with T at most 16 million.
 *  @param done T binary physical terminal flags.
 *  @param actions T indices in [0,action_count).
 *  @param behavior T by action_count behavior probabilities in [0,1], row major.
 *  @param probability (T+1) by action_count target probabilities in [0,1], row major.
 *  @param q (T+1) by action_count finite target Q values, row major.
 *  @param value T+1 finite state expectations, including bootstrap.
 *  @param action_count Action count in [1,4096]; (T+1)*action_count is at most 64 million.
 *  @param gamma Finite discount in [0,1].
 *  @param targets Disjoint writable view of T return targets. Empty inputs may have a null pointer.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Outputs are unchanged on error.
 *  @par Example
 *  @code{.c}
 *  const float reward = 1, done = 1, behavior = 1, probability[] = {1, 1}, state[] = {0, 0};
 *  const int32_t action = 0;
 *  float target;
 *  datamunge_rl_retrace(datamunge_cvec_f32_of(&reward, 1), datamunge_cvec_f32_of(&done, 1),
 *      datamunge_cvec_i32_of(&action, 1), datamunge_cvec_f32_of(&behavior, 1),
 *      datamunge_cvec_f32_of(probability, 2), datamunge_cvec_f32_of(state, 2),
 *      datamunge_cvec_f32_of(state, 2), 1, .9f, datamunge_vec_f32_of(&target, 1)); // 1
 *  @endcode
 *  @par References
 *  Munos et al. (2016), Safe and Efficient Off-Policy Reinforcement Learning.
 *  https://arxiv.org/abs/1606.02647
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_retrace(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_i32 actions,
    datamunge_cvec_f32 behavior,
    datamunge_cvec_f32 probability,
    datamunge_cvec_f32 q,
    datamunge_cvec_f32 value,
    int32_t            action_count,
    float              gamma,
    datamunge_vec_f32  targets);

/** @brief Compute V-trace corrected values and policy-gradient advantages.
 *  @param logp_pi T finite learner log-probabilities for the selected actions.
 *  @param value T+1 finite pre-action values including bootstrap.
 *  @param rewards T finite rewards, with T at most 16 million.
 *  @param done T binary physical terminal flags.
 *  @param logp_behavior T finite behavior log-probabilities for the selected actions.
 *  @param gamma Finite discount in [0,1].
 *  @param corrected Disjoint writable view of T+1 corrected values, including unchanged bootstrap.
 *  @param advantages Disjoint writable view of T policy-gradient advantages.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Outputs are unchanged on error.
 *  @par Example
 *  @code{.c}
 *  const float logp = 0, state[] = {0, 0}, reward = 1, done = 1;
 *  float corrected[2], advantage;
 *  datamunge_rl_v_trace(datamunge_cvec_f32_of(&logp, 1), datamunge_cvec_f32_of(state, 2),
 *      datamunge_cvec_f32_of(&reward, 1), datamunge_cvec_f32_of(&done, 1),
 *      datamunge_cvec_f32_of(&logp, 1), .9f, datamunge_vec_f32_of(corrected, 2),
 *      datamunge_vec_f32_of(&advantage, 1)); // corrected = {1, 0}, advantage = 1
 *  @endcode
 *  @par References
 *  Espeholt et al. (2018), IMPALA. https://arxiv.org/abs/1802.01561
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_v_trace(
    datamunge_cvec_f32 logp_pi,
    datamunge_cvec_f32 value,
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_f32 logp_behavior,
    float              gamma,
    datamunge_vec_f32  corrected,
    datamunge_vec_f32  advantages);

/** @brief Shared finite check for the Float32 inputs. */
static inline bool datamunge_rl_off_policy_finite(float value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Describe invalid rewards, terminal flags or discount, or return NULL. */
static inline const char* datamunge_rl_off_policy_sequence_error(
    datamunge_cvec_f32 reward,
    datamunge_cvec_f32 done,
    float              gamma) {
  if (reward.size != done.size || reward.size > 16000000 || !(gamma >= 0 && gamma <= 1) ||
      (reward.size && (!reward.data || !done.data)))
    return "aligned bounded rewards/terminality and discount in[0,1] required";
  for (size_t t = 0; t < reward.size; ++t) {
    const float terminal = datamunge_cvec_f32_get(done, t);
    if (!datamunge_rl_off_policy_finite(datamunge_cvec_f32_get(reward, t)) ||
        (terminal != 0 && terminal != 1))
      return "finite rewards and binary terminality required";
  }
  return NULL;
}

/** @brief Describe a nonfinite input sequence, or return NULL for a valid view. */
static inline const char* datamunge_rl_off_policy_finite_error(datamunge_cvec_f32 values) {
  if (values.size && !values.data)
    return "finite off-policy values required";
  for (size_t i = 0; i < values.size; ++i)
    if (!datamunge_rl_off_policy_finite(datamunge_cvec_f32_get(values, i)))
      return "finite off-policy values required";
  return NULL;
}

/** @brief Report the first invalid Retrace input in source validation order. */
static inline const char* datamunge_rl_retrace_error(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_i32 actions,
    datamunge_cvec_f32 behavior,
    datamunge_cvec_f32 probability,
    datamunge_cvec_f32 q,
    datamunge_cvec_f32 value,
    int32_t            action_count,
    float              gamma) {
  const char* error = datamunge_rl_off_policy_sequence_error(rewards, done, gamma);
  if (error)
    return error;
  const size_t n = rewards.size;
  if (action_count < 1 || action_count > 4096 ||
      (uint64_t)(n + 1) * (uint64_t)action_count > 64000000 || actions.size != n ||
      (n && !actions.data) || behavior.size != n * (size_t)action_count ||
      probability.size != (n + 1) * (size_t)action_count || q.size != probability.size ||
      value.size != n + 1)
    return "aligned Retrace action/probability/value geometry required";
  if ((error = datamunge_rl_off_policy_finite_error(behavior)) ||
      (error = datamunge_rl_off_policy_finite_error(probability)) ||
      (error = datamunge_rl_off_policy_finite_error(q)) ||
      (error = datamunge_rl_off_policy_finite_error(value)))
    return error;
  for (size_t t = 0; t < n; ++t) {
    const int32_t action = datamunge_cvec_i32_get(actions, t);
    if (action < 0 || action >= action_count)
      return "Retrace action index";
  }
  for (size_t i = 0; i < behavior.size; ++i) {
    const float p = datamunge_cvec_f32_get(behavior, i);
    if (p < 0 || p > 1)
      return "behavior probability range";
  }
  for (size_t i = 0; i < probability.size; ++i) {
    const float p = datamunge_cvec_f32_get(probability, i);
    if (p < 0 || p > 1)
      return "target probability range";
  }
  return NULL;
}

/** @brief Run the source Float32 backward Retrace recurrence over validated views. */
static inline void datamunge_rl_retrace_scan(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_i32 actions,
    datamunge_cvec_f32 behavior,
    datamunge_cvec_f32 probability,
    datamunge_cvec_f32 q,
    datamunge_cvec_f32 value,
    size_t             action_count,
    float              gamma,
    datamunge_vec_f32  targets) {
  float ret = datamunge_cvec_f32_get(value, rewards.size);
  for (size_t t = rewards.size; t-- > 0;) {
    if (datamunge_cvec_f32_get(done, t) > 0)
      ret = 0;
    ret                               = datamunge_cvec_f32_get(rewards, t) + gamma * ret;
    *datamunge_vec_f32_at(targets, t) = ret;
    const size_t index = t * action_count + (size_t)datamunge_cvec_i32_get(actions, t);
    const float  mu    = datamunge_cvec_f32_get(behavior, index);
    const float  ratio = datamunge_cvec_f32_get(probability, index) / (mu < 1e-8f ? 1e-8f : mu);
    const float  rho   = ratio < 1.f ? ratio : 1.f;
    ret = rho * (ret - datamunge_cvec_f32_get(q, index)) + datamunge_cvec_f32_get(value, t);
  }
}

/** @brief Report the first invalid V-trace input in source validation order. */
static inline const char* datamunge_rl_v_trace_error(
    datamunge_cvec_f32 logp_pi,
    datamunge_cvec_f32 value,
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_f32 logp_behavior,
    float              gamma) {
  const char* error = datamunge_rl_off_policy_sequence_error(rewards, done, gamma);
  if (error)
    return error;
  if (logp_pi.size != rewards.size || logp_behavior.size != rewards.size ||
      value.size != rewards.size + 1)
    return "aligned V-trace log-probability/value geometry required";
  if ((error = datamunge_rl_off_policy_finite_error(logp_pi)) ||
      (error = datamunge_rl_off_policy_finite_error(logp_behavior)))
    return error;
  return datamunge_rl_off_policy_finite_error(value);
}

/** @brief Convert two log probabilities to a Float32 ratio clipped at one. */
static inline float datamunge_rl_v_trace_ratio(float logp_pi, float logp_behavior) {
  const float ratio = expf(logp_pi - logp_behavior);
  return ratio < 1.f ? ratio : 1.f;
}

/** @brief Calculate V-trace outputs after validating their inputs and layout. */
static inline void datamunge_rl_v_trace_scan(
    datamunge_cvec_f32 logp_pi,
    datamunge_cvec_f32 value,
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_f32 logp_behavior,
    float              gamma,
    datamunge_vec_f32  corrected,
    datamunge_vec_f32  advantages) {
  const size_t n                      = rewards.size;
  *datamunge_vec_f32_at(corrected, n) = datamunge_cvec_f32_get(value, n);
  for (size_t t = n; t-- > 0;) {
    const float rho = datamunge_rl_v_trace_ratio(
        datamunge_cvec_f32_get(logp_pi, t), datamunge_cvec_f32_get(logp_behavior, t));
    const float cont           = 1 - datamunge_cvec_f32_get(done, t);
    const float pre            = datamunge_cvec_f32_get(value, t);
    const float next           = datamunge_cvec_f32_get(value, t + 1);
    const float next_corrected = *datamunge_vec_f32_at(corrected, t + 1);
    const float reward         = datamunge_cvec_f32_get(rewards, t);
    const float delta          = rho * (reward + gamma * cont * next - pre);
    *datamunge_vec_f32_at(corrected, t) =
        pre + delta + gamma * cont * rho * (next_corrected - next);
    *datamunge_vec_f32_at(advantages, t) = rho * (reward + gamma * cont * next_corrected - pre);
  }
}

DATAMUNGE_C_END
#endif
