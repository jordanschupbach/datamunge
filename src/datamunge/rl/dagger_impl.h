/** @file dagger_impl.h
 *  @brief Shared C rollout for the native entry point and C++ callback adapter. */
#ifndef DATAMUNGE_RL_DAGGER_IMPL_H
#define DATAMUNGE_RL_DAGGER_IMPL_H
#include <datamunge/rl/dagger.h>

/** @brief Validate geometry and callback availability before advancing the engine. */
static inline datamunge_status
datamunge_rl_dagger_options(datamunge_cvec_i32 starts, int32_t horizon, bool ready) {
  if (horizon < 1 || starts.size > INT32_MAX || (starts.size && !starts.data) || !ready)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dagger_collect: invalid rollout options");
  return DATAMUNGE_OK;
}

/** @brief Native rollout after validation. The C++ instantiation binds its callbacks statically. */
#ifdef __cplusplus
template<class Callbacks>
#endif
static inline datamunge_status datamunge_rl_dagger_rollout(
    datamunge_cvec_i32 starts,
    int32_t            goal,
    int32_t            horizon,
    uint32_t           expert_every,
#ifdef __cplusplus
    const Callbacks* callbacks
#else
    const datamunge_rl_DaggerCallbacks* callbacks
#endif
) {
  void* user = callbacks->user;
  for (size_t episode = 0; episode < starts.size; ++episode) {
    int32_t state = datamunge_cvec_i32_get(starts, episode);
    for (int32_t step = 0; step < horizon && state != goal; ++step) {
      datamunge_rl_DaggerVisit visit;
      visit.episode = (int32_t)episode;
      visit.state   = state;
      DATAMUNGE_TRY(callbacks->expert(user, state, &visit.label));
      visit.used_expert = expert_every && callbacks->draw(user) % expert_every == 0;
      if (visit.used_expert)
        visit.action = visit.label;
      else
        DATAMUNGE_TRY(callbacks->learner(user, state, &visit.action));
      DATAMUNGE_TRY(callbacks->move(user, state, visit.action, &visit.next));
      DATAMUNGE_TRY(callbacks->visit(user, &visit));
      state = visit.next;
    }
  }
  return DATAMUNGE_OK;
}

#endif
