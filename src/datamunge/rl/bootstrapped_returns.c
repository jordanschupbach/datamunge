/** @file bootstrapped_returns.c
 *  @brief Canonical Float32 generalized advantage estimation recurrence. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <datamunge/rl/bootstrapped_returns.h>

datamunge_status datamunge_rl_native_gae(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 values,
    datamunge_cvec_f32 bootstraps,
    datamunge_cvec_f32 done,
    float              gamma,
    float              lambda,
    datamunge_vec_f32  advantages,
    datamunge_vec_f32  targets) {
  const size_t n = rewards.size;
  if (!datamunge_rl_native_gae_options(n, values.size, bootstraps.size, done.size, gamma, lambda) ||
      advantages.size != n || targets.size != n ||
      (n && (!rewards.data || !values.data || !bootstraps.data || !done.data || !advantages.data ||
             !targets.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_GAE_OPTIONS_ERROR);
  if (!datamunge_rl_native_gae_scan(
          rewards, values, bootstraps, done, gamma, lambda, advantages, targets))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_GAE_SAMPLE_ERROR);
  return DATAMUNGE_OK;
}
