/** @file off_policy.c
 *  @brief Native entry points for checked, source-rounded off-policy targets. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <datamunge/rl/off_policy.h>

datamunge_status datamunge_rl_retrace(
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_i32 actions,
    datamunge_cvec_f32 behavior,
    datamunge_cvec_f32 probability,
    datamunge_cvec_f32 q,
    datamunge_cvec_f32 value,
    int32_t            action_count,
    float              gamma,
    datamunge_vec_f32  targets) {
  const char* error = datamunge_rl_retrace_error(
      rewards, done, actions, behavior, probability, q, value, action_count, gamma);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (targets.size != rewards.size || (targets.size && !targets.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aligned Retrace output required");
  datamunge_rl_retrace_scan(
      rewards,
      done,
      actions,
      behavior,
      probability,
      q,
      value,
      (size_t)action_count,
      gamma,
      targets);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_v_trace(
    datamunge_cvec_f32 logp_pi,
    datamunge_cvec_f32 value,
    datamunge_cvec_f32 rewards,
    datamunge_cvec_f32 done,
    datamunge_cvec_f32 logp_behavior,
    float              gamma,
    datamunge_vec_f32  corrected,
    datamunge_vec_f32  advantages) {
  const char* error =
      datamunge_rl_v_trace_error(logp_pi, value, rewards, done, logp_behavior, gamma);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (!corrected.data || corrected.size != value.size || advantages.size != rewards.size ||
      (advantages.size && !advantages.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aligned V-trace outputs required");
  datamunge_rl_v_trace_scan(
      logp_pi, value, rewards, done, logp_behavior, gamma, corrected, advantages);
  return DATAMUNGE_OK;
}
