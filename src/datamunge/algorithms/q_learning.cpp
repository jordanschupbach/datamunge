/// @file q_learning.cpp
/// @brief C++ callback, ownership and distribution adapters for tabular control.
#include <datamunge/algorithms/tabular_rl.h>

#include <datamunge/algorithms/tabular_rl.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

/// @brief Borrow a C++ environment for a synchronous native call.
class Environment {
 public:
  explicit Environment(const TabularEnvironment& env) : env_(env) {}

  datamunge_algorithms_TabularEnvironment native() {
    return {
        env_.num_states,
        env_.num_actions,
        env_.reset ? reset : nullptr,
        env_.step ? step : nullptr,
        this};
  }

 private:
  static datamunge_status reset(std::size_t* state, void* user) noexcept {
    return base::guard([&] { *state = static_cast<Environment*>(user)->env_.reset(); });
  }
  static datamunge_status
  step(std::size_t s, std::size_t a, datamunge_algorithms_StepResult* out, void* user) noexcept {
    return base::guard([&] {
      const auto t = static_cast<Environment*>(user)->env_.step(s, a);
      *out         = {t.next_state, t.reward, t.terminal};
    });
  }

  const TabularEnvironment& env_;
};

/// @brief Preserve the platform's original standard-library mapping of MT19937-64 words to draws.
class Draws {
 public:
  explicit Draws(std::uint64_t seed) : rng_(seed) {}
  datamunge_algorithms_TabularDraws native() { return {unit, action, this}; }

 private:
  static datamunge_status unit(void* user, double* out) noexcept {
    return base::guard([&] {
      std::uniform_real_distribution<double> distribution(0, 1);
      *out = distribution(static_cast<Draws*>(user)->rng_);
    });
  }
  static datamunge_status action(void* user, std::size_t count, std::size_t* out) noexcept {
    return base::guard([&] {
      std::uniform_int_distribution<std::size_t> distribution(0, count - 1);
      *out = distribution(static_cast<Draws*>(user)->rng_);
    });
  }
  std::mt19937_64 rng_;
};

/// @brief Copy the actual native table into the row-vector layout of the public API.
std::vector<std::vector<double>>
copy_table(const double* q, std::size_t states, std::size_t actions) {
  std::vector<std::vector<double>> table;
  table.reserve(states);
  for (std::size_t s = 0; s < states; ++s)
    table.emplace_back(q + s * actions, q + (s + 1) * actions);
  return table;
}

/// @brief Copy the result, work counters and episode vectors shared by both wrappers.
template<class Run>
void finish(const datamunge_algorithms_TabularRun& native, Run& out) {
  out.result.q = copy_table(native.q, native.num_states, native.num_actions);
  out.result.greedy_policy.assign(native.greedy_policy, native.greedy_policy + native.num_states);
  if (native.episodes) {
    out.result.episode_returns.assign(
        native.episode_returns, native.episode_returns + native.episodes);
    out.episode_steps.assign(native.episode_steps, native.episode_steps + native.episodes);
    out.terminated.assign(native.terminated, native.terminated + native.episodes);
  }
  out.reset_calls         = native.reset_calls;
  out.transitions         = native.transitions;
  out.exploratory_actions = native.exploratory_actions;
  out.greedy_actions      = native.greedy_actions;
}

/// @brief Pass training controls and a platform-compatible draw source to the selected native
/// algorithm.
template<class Options, class Run, class Learn>
void train(
    const TabularEnvironment&                   e,
    const RLParameters&                         p,
    Options                                     options,
    Learn                                       learn,
    const datamunge_algorithms_TabularObserver* observer,
    Run&                                        out) {
  Environment                     env(e);
  Draws                           draws(p.seed);
  auto                            source = draws.native();
  datamunge_algorithms_TabularRun native{};
  base::check(learn(
      env.native(),
      {p.learning_rate, p.discount, p.epsilon, p.episodes, p.max_steps, p.seed},
      {options.max_table_entries,
       options.max_episodes,
       options.max_transitions,
       options.max_trace_entries},
      &source,
      observer,
      &native));
  const base::Handle<datamunge_algorithms_TabularRun, datamunge_algorithms_TabularRun_free> owner(
      &native);
  finish(native, out);
  if constexpr (requires { out.action_selections; })
    out.action_selections = native.action_selections;
}

/// @brief Retain the actual initialized table for either C++ trace result.
template<class Trace>
datamunge_status
initial(void* user, const double* q, std::size_t states, std::size_t actions) noexcept {
  return base::guard(
      [&] { static_cast<Trace*>(user)->initial_q = copy_table(q, states, actions); });
}

/// @brief Store one native Q-learning update.
datamunge_status q_update(void* user, const datamunge_algorithms_TabularUpdate* u) noexcept {
  return base::guard([&] {
    static_cast<QLearningTrace*>(user)->steps.push_back(
        {u->choice.episode,
         u->time,
         u->choice.state,
         u->choice.action,
         u->step.next_state,
         u->step.reward,
         u->step.terminal,
         u->choice.draw,
         u->choice.explored,
         u->bootstrap_action,
         u->bootstrap,
         u->before,
         u->target,
         u->after,
         u->episode_return});
  });
}

/// @brief Store one real SARSA choice, including choices unused at a step cap.
datamunge_status sarsa_select(
    void*                                     user,
    const datamunge_algorithms_TabularAction* choice) noexcept {
  return base::guard([&] {
    static_cast<SarsaRun*>(user)->actions.push_back(
        {choice->episode, choice->state, choice->action, choice->draw, choice->explored});
  });
}

/// @brief Store one actual on-policy update.
datamunge_status sarsa_update(void* user, const datamunge_algorithms_TabularUpdate* u) noexcept {
  return base::guard([&] {
    static_cast<SarsaRun*>(user)->steps.push_back(
        {u->choice.episode,
         u->time,
         u->choice.state,
         u->choice.action,
         u->step.next_state,
         u->step.reward,
         u->step.terminal,
         u->bootstrap_action,
         u->bootstrap,
         u->before,
         u->target,
         u->after});
  });
}

/// @brief Own the deterministic native fixture separately in each C++ callback.
TabularEnvironment fixture(
    datamunge_algorithms_TabularFixtureKind kind,
    std::size_t                             rows,
    std::size_t                             columns,
    double                                  reward,
    double                                  cliff_reward) {
  datamunge_algorithms_TabularFixture native{};
  base::check(
      datamunge_algorithms_tabular_fixture(kind, rows, columns, reward, cliff_reward, &native));
  return {
      native.states,
      native.actions,
      [native] { return native.start; },
      [native](std::size_t state, std::size_t action) {
        auto       context = native;
        const auto env     = datamunge_algorithms_tabular_fixture_environment(&context);
        datamunge_algorithms_StepResult step{};
        base::check(env.step(state, action, &step, env.user));
        return StepResult{step.next_state, step.reward, step.terminal};
      }};
}

/// @brief Store actual rollout states and transition data.
datamunge_status rollout_step(
    void*       user,
    bool        first,
    std::size_t state,
    std::size_t action,
    double      reward) noexcept {
  return base::guard([&] {
    auto& out = *static_cast<TabularPolicyRollout*>(user);
    out.states.push_back(state);
    if (!first) {
      out.actions.push_back(action);
      out.rewards.push_back(reward);
    }
  });
}

} // namespace

QLearningResult q_learning(const TabularEnvironment& env, const RLParameters& p) {
  return q_learning_run(env, p).result;
}

QLearningRun
q_learning_run(const TabularEnvironment& env, const RLParameters& p, QLearningOptions options) {
  QLearningRun out;
  train(env, p, options, datamunge_algorithms_q_learning_run, nullptr, out);
  return out;
}

QLearningTrace
q_learning_trace(const TabularEnvironment& env, const RLParameters& p, QLearningOptions options) {
  QLearningTrace                             out;
  const datamunge_algorithms_TabularObserver observer{
      initial<QLearningTrace>, nullptr, q_update, &out};
  train(env, p, options, datamunge_algorithms_q_learning_run, &observer, out.run);
  return out;
}

SarsaRun
sarsa_run(const TabularEnvironment& env, const RLParameters& p, const SarsaOptions& options) {
  SarsaRun out;
  train(env, p, options, datamunge_algorithms_sarsa_run, nullptr, out);
  return out;
}

SarsaRun
sarsa_trace(const TabularEnvironment& env, const RLParameters& p, const SarsaOptions& options) {
  SarsaRun                                   out;
  const datamunge_algorithms_TabularObserver observer{
      initial<SarsaRun>, sarsa_select, sarsa_update, &out};
  train(env, p, options, datamunge_algorithms_sarsa_run, &observer, out);
  return out;
}

QLearningResult sarsa(const TabularEnvironment& env, const RLParameters& p) {
  return sarsa_run(env, p).result;
}

TabularEnvironment tabular_corridor(std::size_t states, double reward) {
  return fixture(DATAMUNGE_TABULAR_CORRIDOR, 1, states, reward, 0);
}

TabularEnvironment tabular_grid(std::size_t side, double reward) {
  return fixture(DATAMUNGE_TABULAR_GRID, side, side, reward, 0);
}

TabularEnvironment
tabular_cliff(std::size_t rows, std::size_t columns, double reward, double cliff_reward) {
  return fixture(DATAMUNGE_TABULAR_CLIFF, rows, columns, reward, cliff_reward);
}

TabularPolicyRollout tabular_policy_rollout(
    const TabularEnvironment&       env,
    const std::vector<std::size_t>& policy,
    std::size_t                     max_steps,
    std::size_t                     max_entries) {
  Environment          adapter(env);
  TabularPolicyRollout out;
  base::check(datamunge_algorithms_tabular_policy_rollout(
      adapter.native(),
      policy.data(),
      policy.size(),
      max_steps,
      max_entries,
      rollout_step,
      &out,
      &out.total_reward,
      &out.terminal));
  return out;
}

std::vector<double> trailing_return_mean(const std::vector<double>& returns, std::size_t window) {
  std::vector<double> out(returns.size());
  base::check(datamunge_algorithms_trailing_return_mean(
      returns.data(), returns.size(), window, out.data()));
  return out;
}
} // namespace datamunge::algorithms
