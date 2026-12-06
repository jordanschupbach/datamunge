/** @file bootstrapped_returns.h
 *  @brief Float32 generalized advantage estimation with explicit next-state bootstraps. */
#ifndef DATAMUNGE_RL_BOOTSTRAPPED_RETURNS_H
#define DATAMUNGE_RL_BOOTSTRAPPED_RETURNS_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Compute chronological Float32 advantages and targets.
 *  A boundary cuts the advantage recurrence. Its actual next-state bootstrap still enters
 *  the delta, so a time limit can retain a nonzero next-state value.
 *  @param rewards Finite transition rewards.
 *  @param values Finite pre-action values, same extent as rewards.
 *  @param bootstraps Finite next-state values, same extent as rewards.
 *  @param done Binary terminal or time-limit flags, same extent as rewards.
 *  @param gamma Finite discount in [0,1].
 *  @param lambda Finite trace decay in [0,1].
 *  @param advantages Output view with the input extent, disjoint from inputs and targets.
 *  @param targets Output view with the input extent, disjoint from inputs and advantages.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid views or values. If a
 *          sample is invalid the already processed suffix is written.
 *  @par Example
 *  @code{.c}
 *  const float reward = 2, value = 1, bootstrap = 3, done = 1;
 *  float advantage, target;
 *  datamunge_rl_native_gae(datamunge_cvec_f32_of(&reward, 1), datamunge_cvec_f32_of(&value, 1),
 *      datamunge_cvec_f32_of(&bootstrap, 1), datamunge_cvec_f32_of(&done, 1), .5f, 1,
 *      datamunge_vec_f32_of(&advantage, 1), datamunge_vec_f32_of(&target, 1));
 *  // advantage = 2.5, target = 3.5
 *  @endcode
 *  @par References
 *  Schulman et al. (2016), Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_native_gae(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 bootstraps,
    datamunge_cvec_f32 done,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets);

/** @brief Test a finite Float32 value in both C and C++. */
static inline bool datamunge_rl_finite_f32(float value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Diagnostic for incompatible extents or coefficients outside [0,1]. */
#define DATAMUNGE_RL_GAE_OPTIONS_ERROR "native GAE shape or coefficient"
/** @brief Diagnostic for an invalid transition sample. */
#define DATAMUNGE_RL_GAE_SAMPLE_ERROR "native GAE nonfinite value or nonbinary boundary"

/** @brief Check the input extents and coefficients before allocating output vectors. */
static inline bool datamunge_rl_native_gae_options(
    size_t n,
    size_t values,
    size_t bootstraps,
    size_t done,
    float  gamma,
    float  lambda) {
  if (values != n || bootstraps != n || done != n)
    return false;
  return gamma >= 0 && gamma <= 1 && lambda >= 0 && lambda <= 1;
}

/** @brief Shared reverse recurrence used after validating the caller's views and options. */
static inline bool datamunge_rl_native_gae_scan(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 bootstraps,
    datamunge_cvec_f32 done,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets) {
  const size_t n         = rewards.size;
  float        advantage = 0;
  for (size_t t = n; t-- > 0;) {
    const float reward    = datamunge_cvec_f32_get(rewards, t);
    const float value     = datamunge_cvec_f32_get(values, t);
    const float bootstrap = datamunge_cvec_f32_get(bootstraps, t);
    const float boundary  = datamunge_cvec_f32_get(done, t);
    if (!datamunge_rl_finite_f32(reward) || !datamunge_rl_finite_f32(value) ||
        !datamunge_rl_finite_f32(bootstrap) || (boundary != 0 && boundary != 1))
      return false;
    const float delta                    = reward + gamma * bootstrap - value;
    advantage                            = delta + gamma * lambda * (1 - boundary) * advantage;
    *datamunge_vec_f32_at(advantages, t) = advantage;
    *datamunge_vec_f32_at(targets, t)    = advantage + value;
  }
  return true;
}

DATAMUNGE_C_END
#endif
