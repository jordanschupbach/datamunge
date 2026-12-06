/** @file bandit_selection.c
 *  @brief Native checked entry points for RL bandit selection. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <datamunge/rl/bandit_selection.h>

/** @brief Validate storage for a C caller before inspecting the estimates. */
static const char* values_error(datamunge_cvec_f32 values, bool nonnegative) {
  return values.size && !values.data ? "nonempty arm statistics required"
                                     : datamunge_rl_bandit_values_error(values, nonnegative);
}

/** @brief Validate C statistic storage in source order. */
static const char* statistics_error(datamunge_cvec_i32 counts, datamunge_cvec_f32 values) {
  const char* error = values_error(values, false);
  if (error)
    return error;
  return counts.size && !counts.data ? "aligned arm counts required"
                                     : datamunge_rl_bandit_counts_error(counts, values.size);
}

datamunge_status datamunge_rl_bandit_epsilon_greedy(
    datamunge_cvec_f32              q,
    float                           epsilon,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm) {
  const char* error = values_error(q, false);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (!(epsilon >= 0 && epsilon <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_BANDIT_EPSILON_ERROR);
  if (!draws || !draws->uniform || !draws->raw || !arm)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "epsilon-greedy needs draws and an output");
  *arm = datamunge_rl_bandit_explores(draws->uniform(draws->user), epsilon)
             ? datamunge_rl_bandit_exploration_arm(draws->raw(draws->user), q.size)
             : datamunge_rl_bandit_greedy_arm(q);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_bandit_ucb(
    datamunge_cvec_i32 visits,
    datamunge_cvec_f32 q,
    int32_t            time,
    float              scale,
    int32_t*           arm) {
  const char* error = statistics_error(visits, q);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (!arm || !datamunge_rl_bandit_ucb_valid(time, scale))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_BANDIT_UCB_ERROR);
  *arm = datamunge_rl_bandit_ucb_arm(visits, q, time, scale);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_bandit_thompson_gaussian(
    datamunge_cvec_i32              visits,
    datamunge_cvec_f32              sums,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm) {
  const char* error = statistics_error(visits, sums);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (!draws || !draws->normal || !arm)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Gaussian Thompson sampling needs draws and an output");
  *arm = datamunge_rl_bandit_gaussian_arm(visits, sums, draws);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_bandit_thompson_beta(
    datamunge_cvec_f32              wins,
    datamunge_cvec_f32              losses,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm) {
  const char* error = values_error(wins, true);
  if (!error)
    error = values_error(losses, true);
  if (!error && wins.size != losses.size)
    error = "aligned beta counts required";
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  if (!draws || !draws->gamma || !arm)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Beta Thompson sampling needs draws and an output");
  *arm = datamunge_rl_bandit_beta_arm(wins, losses, draws);
  return DATAMUNGE_OK;
}
