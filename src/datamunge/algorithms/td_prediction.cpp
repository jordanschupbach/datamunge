/// @file td_prediction.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/td_prediction.h).
#include <datamunge/algorithms/td_prediction.h>
#include <datamunge/algorithms/td_prediction.hpp>
#include <datamunge/base/bridge.hpp>
#include <memory>
namespace datamunge::algorithms {
/// @brief Helpers for td_prediction.cpp.
namespace {
/// @brief Calls the borrowed reset callback from C.
/// @param state Receives the initial state.
/// @param user The TabularEnvironment.
/// @return The callback status.
datamunge_status reset(std::size_t* state, void* user) {
  return base::guard([&] { *state = static_cast<const TabularEnvironment*>(user)->reset(); });
}
/// @brief Calls the borrowed step callback from C.
/// @param s Current state.
/// @param a Action.
/// @param out Receives the transition.
/// @param user The TabularEnvironment.
/// @return The callback status.
datamunge_status step(std::size_t s, std::size_t a, datamunge_algorithms_StepResult* out, void* user) {
  return base::guard([&] {
    const auto r = static_cast<const TabularEnvironment*>(user)->step(s, a);
    *out         = {r.next_state, r.reward, r.terminal};
  });
}
/// @brief Runs the C kernel and converts (and releases) its run.
/// @param env Borrowed environment.
/// @param policy Action per state.
/// @param p Controls.
/// @param o Caps.
/// @param capture Whether to record.
/// @return Owned C++ run.
TDPredictionRun execute(
    const TabularEnvironment&       env,
    const std::vector<std::size_t>& policy,
    const RLParameters&             p,
    const TDPredictionOptions&      o,
    bool                            capture) {
  const datamunge_algorithms_TabularEnvironment ce{
      env.num_states,
      env.num_actions,
      env.reset ? reset : nullptr,
      env.step ? step : nullptr,
      const_cast<void*>(static_cast<const void*>(&env))};
  const datamunge_algorithms_RLParameters cp{
      p.learning_rate, p.discount, p.epsilon, p.episodes, p.max_steps, p.seed};
  const datamunge_algorithms_TDPredictionOptions co{
      o.max_states, o.max_episodes, o.max_transitions, o.max_history_values};
  struct Owner {
    datamunge_algorithms_TDPredictionRun c{};
    ~Owner() { datamunge_algorithms_TDPredictionRun_free(&c); }
  } owner;
  base::check((capture ? datamunge_algorithms_td_prediction_trace : datamunge_algorithms_td_prediction_run)(
      &ce, policy.data(), policy.size(), cp, co, &owner.c));
  const auto&     c = owner.c;
  TDPredictionRun r;
  r.result.value.assign(c.value, c.value + c.num_states);
  r.result.episode_returns.assign(c.episode_returns, c.episode_returns + c.episode_count);
  r.resets      = c.resets;
  r.transitions = c.transitions;
  r.terminated  = c.terminated;
  r.truncated   = c.truncated;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back(
        {s.episode,
         s.step,
         s.state,
         s.action,
         s.next_state,
         s.reward,
         s.terminal,
         s.before,
         s.successor,
         s.target,
         s.error,
         s.after});
  }
  r.episodes.reserve(c.snapshot_count);
  for (std::size_t k = 0; k < c.snapshot_count; ++k) {
    const auto&   e = c.episodes[k];
    const double* v = c.episode_values + k * c.num_states;
    r.episodes.push_back(
        {e.episode, e.transitions, e.return_value, e.terminated, e.truncated, std::vector<double>(v, v + c.num_states)});
  }
  return r;
}
} // namespace
TDPredictionRun td_prediction_run(
    const TabularEnvironment&       env,
    const std::vector<std::size_t>& policy,
    const RLParameters&             params,
    const TDPredictionOptions&      options) {
  return execute(env, policy, params, options, false);
}
TDPredictionRun td_prediction_trace(
    const TabularEnvironment&       env,
    const std::vector<std::size_t>& policy,
    const RLParameters&             params,
    const TDPredictionOptions&      options) {
  return execute(env, policy, params, options, true);
}
TDPredictionResult td_prediction(
    const TabularEnvironment&       env,
    const std::vector<std::size_t>& policy,
    const RLParameters&             params) {
  return td_prediction_run(env, policy, params).result;
}
TabularEnvironment td_random_walk_environment(std::uint64_t seed) {
  auto walk = std::make_shared<datamunge_algorithms_TDRandomWalk>();
  datamunge_algorithms_TDRandomWalk_init(walk.get(), seed);
  return {
      7,
      1,
      [] { return std::size_t{3}; },
      [walk](std::size_t s, std::size_t a) {
        const auto env = datamunge_algorithms_td_random_walk_environment(walk.get());
        datamunge_algorithms_StepResult out{};
        base::check(env.step(s, a, &out, env.user));
        return StepResult{out.next_state, out.reward, out.terminal};
      }};
}
std::vector<double> td_random_walk_truth() {
  std::vector<double> out(7);
  datamunge_algorithms_td_random_walk_truth(out.data());
  return out;
}
double td_random_walk_rmse(const std::vector<double>& values) {
  double out = 0;
  base::check(datamunge_algorithms_td_random_walk_rmse(values.data(), values.size(), &out));
  return out;
}
} // namespace datamunge::algorithms
