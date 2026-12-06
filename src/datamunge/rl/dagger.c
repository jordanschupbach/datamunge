/** @file dagger.c
 *  @brief Canonical DAgger rollout and callback ordering. */
#include "dagger_impl.h"

datamunge_status datamunge_rl_dagger_collect(
    datamunge_cvec_i32                  starts,
    int32_t                             goal,
    int32_t                             horizon,
    uint32_t                            expert_every,
    const datamunge_rl_DaggerCallbacks* callbacks) {
  const bool ready = callbacks && callbacks->learner && callbacks->expert && callbacks->move &&
                     callbacks->visit && (!expert_every || callbacks->draw);
  DATAMUNGE_TRY(datamunge_rl_dagger_options(starts, horizon, ready));
  return datamunge_rl_dagger_rollout(starts, goal, horizon, expert_every, callbacks);
}
