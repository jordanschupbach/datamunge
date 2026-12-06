/// @file dagger.cpp
/// @brief Adapt C++ policy and environment callbacks to native DAgger collection.
#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/dagger.hpp>

#include "dagger_impl.h"

namespace datamunge::rl {

/// @brief Statically bound callbacks for the C++ instantiation of the rollout.
namespace {

/// @brief Borrow policies, environment and engine, and own the recorded result.
struct Rollout {
  const std::function<int(int)>&      learner_policy; ///< Borrowed learner.
  const std::function<int(int)>&      expert_policy;  ///< Borrowed expert.
  const std::function<int(int, int)>& transition;     ///< Borrowed transition callback.
  std::mt19937&                       rng;            ///< Borrowed mixing engine.
  std::vector<std::array<int, 6>>     trace;          ///< Expert-labeled visits.
  void*                               user; ///< This object's address for the native driver.

  /// @brief Store the expert's action for the current state.
  static datamunge_status expert(void* user, std::int32_t state, std::int32_t* out) {
    *out = static_cast<Rollout*>(user)->expert_policy(state);
    return DATAMUNGE_OK;
  }

  /// @brief Store the learner's action for the current state.
  static datamunge_status learner(void* user, std::int32_t state, std::int32_t* out) {
    *out = static_cast<Rollout*>(user)->learner_policy(state);
    return DATAMUNGE_OK;
  }

  /// @brief Store the environment's next state.
  static datamunge_status
  move(void* user, std::int32_t state, std::int32_t action, std::int32_t* out) {
    *out = static_cast<Rollout*>(user)->transition(state, action);
    return DATAMUNGE_OK;
  }

  /// @brief Draw once from the caller's random engine.
  static std::uint32_t draw(void* user) {
    return static_cast<std::uint32_t>(static_cast<Rollout*>(user)->rng());
  }

  /// @brief Append the native visit as a C++ result row.
  static datamunge_status visit(void* user, const datamunge_rl_DaggerVisit* v) {
    static_cast<Rollout*>(user)->trace.push_back(
        {v->episode, v->state, v->action, v->next, v->label, v->used_expert});
    return DATAMUNGE_OK;
  }
};

} // namespace

std::vector<std::array<int, 6>> dagger_collect(
    std::span<const int>                starts,
    int                                 goal,
    int                                 horizon,
    const std::function<int(int)>&      learner,
    const std::function<int(int)>&      expert,
    const std::function<int(int, int)>& move,
    std::mt19937&                       rng,
    std::uint32_t                       expert_every) {
  const auto episodes = datamunge_cvec_i32_of(starts.data(), starts.size());
  if (const auto status = datamunge_rl_dagger_options(episodes, horizon, learner && expert && move);
      status != DATAMUNGE_OK)
    base::check(status);
  Rollout state{learner, expert, move, rng, {}, nullptr};
  state.user = &state;
  // This instantiation and its callbacks execute entirely within C++ frames.
  datamunge_rl_dagger_rollout(episodes, goal, horizon, expert_every, &state);
  return std::move(state.trace);
}

} // namespace datamunge::rl
