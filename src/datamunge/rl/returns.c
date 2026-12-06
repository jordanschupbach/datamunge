/** @file returns.c
 *  @brief Native validated Float32 return and advantage calculations. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include <datamunge/rl/returns.h>

/** @brief Check a writable view's extent, backing storage and distinct element addresses. */
static bool writable(datamunge_vec_f32 view, size_t count) {
  return view.size == count && (!count || view.data) && (count < 2 || view.stride);
}

/** @brief Check native view backing storage before running shared trajectory validation. */
static datamunge_status
check_trajectory(datamunge_cvec_f32 rewards, datamunge_cvec_f32 done, float gamma) {
  const bool valid = !rewards.size || (rewards.data && done.data);
  return datamunge_rl_returns_check_trajectory_impl(rewards, done, gamma, valid);
}

datamunge_status
datamunge_rl_returns_trajectory(datamunge_cvec_f32 rewards, datamunge_cvec_f32 done, float gamma) {
  return check_trajectory(rewards, done, gamma);
}

datamunge_status datamunge_rl_discounted_returns(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    float              gamma,
    float              bootstrap,
    datamunge_vec_f32  returns) {
  DATAMUNGE_TRY(check_trajectory(rewards, done, gamma));
  DATAMUNGE_TRY(datamunge_rl_returns_check_bootstrap_impl(bootstrap));
  if (!writable(returns, rewards.size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid discounted returns output view");
  datamunge_rl_returns_discounted_scan_impl(rewards, done, gamma, bootstrap, returns);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_gae(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 done,
    float              bootstrap,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets) {
  DATAMUNGE_TRY(check_trajectory(rewards, done, gamma));
  const bool valid = writable(advantages, rewards.size) && writable(targets, rewards.size) &&
                     (!rewards.size || (values.data && advantages.data != targets.data));
  DATAMUNGE_TRY(
      datamunge_rl_returns_check_gae_impl(rewards.size, values, bootstrap, lambda, valid));
  datamunge_rl_returns_gae_scan_impl(
      rewards, values, done, bootstrap, gamma, lambda, advantages, targets);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_rollout_flatten(
    size_t                     environments,
    datamunge_rl_RolloutRead   read,
    datamunge_rl_RolloutAppend append,
    void*                      user) {
  if (!read || !append)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid rollout flatten callbacks");
  return datamunge_rl_returns_rollout_flatten_impl(environments, read, append, user);
}
