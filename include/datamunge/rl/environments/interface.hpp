// datamunge::nn port: copied from tflow_examples src/common/rl/env.h (TF-free dynamics; checked
// native public inputs). Environment interface shared by the reinforcement learning examples.
//
// Modelled on the Gymnasium API: reset() returns the first observation,
// step() returns the next observation, a reward, and two end-of-episode
// flags: `terminated` (the MDP reached a terminal state) and `truncated`
// (a time limit cut the episode short; bootstrapping is still valid).
#pragma once
/// @file interface.hpp
/// @brief Native interface simulation components for explicit caller-owned rollouts.

#include <datamunge/rl/environments/interface.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <datamunge/base/bridge.hpp>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// @brief Seeded simulation components with explicit actions and owning observations; callers own
/// every policy and rollout.
namespace datamunge::rl::environments {

struct ActionSpace;

/// @brief Adapters for the shared C action contract.
namespace interface_detail {

/// @brief Translate a native failure to the original C++ exception.
inline void check(datamunge_status status) {
  if (status != DATAMUNGE_OK)
    base::check(status);
}

/// @brief Preserve the standard library Float32 uniform stream for this caller.
inline float draw_uniform(std::mt19937_64* user, float low, float high) {
  return std::uniform_real_distribution<float>(low, high)(*user);
}

/// @brief Borrow a descriptor and its current bound buffers for a native call.
inline datamunge_rl_ActionSpace native_view(const ActionSpace& space);

} // namespace interface_detail

/// @brief Owning flattened Float32 observation values; no tensor or model lifetime is borrowed.
/// @par Example
/// @code
/// dm::rl::environments::Obs observation{0.f,1.f};
/// @endcode
using Obs = std::vector<float>;

// Either a discrete action (an index) or a continuous one (a vector).
/// @brief Own the Action simulation state or interface.
///
/// This value owns its described fields; it has no global state or hidden random generator.
/// Returned owning values remain valid after the source object is destroyed. Borrowed buffers
/// require the owner to remain alive and expire when their storage changes.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::Action obj(0);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
struct Action {
  int discrete = -1; ///< Discrete action index; default-1 marks an unused discrete field.
  std::vector<float>
      continuous; ///< Owning continuous action coordinates; empty for a discrete action.

  /// @brief Construct an owning discrete or continuous action value.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::Action obj;
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Action() = default;
  /// @brief Construct an owning discrete or continuous action value.
  /// @param a Discrete action index or owning action vector, according to this overload.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::Action obj(1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Action(int a) : discrete(a) {} // NOLINT: implicit by design
  /// @brief Construct an owning discrete or continuous action value.
  /// @param a Discrete action index or owning action vector, according to this overload.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::Action obj(std::vector<float>{.2f});
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Action(std::vector<float> a) : continuous(std::move(a)) {} // NOLINT: implicit by design
  /// @brief Construct an owning discrete or continuous action value.
  /// @param a Discrete action index or owning action vector, according to this overload.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::Action obj({.2f});
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Action(std::initializer_list<float> a) : continuous(a) {} // NOLINT: implicit by design
};

/// @brief Own the ActionSpace simulation state or interface.
///
/// This value owns its described fields; it has no global state or hidden random generator.
/// Returned owning values remain valid after the source object is destroyed. Borrowed buffers
/// require the owner to remain alive and expire when their storage changes.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;auto obj=e::ActionSpace::Discrete(2);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
struct ActionSpace {
  /// @brief Source action-direction or reward-family enumeration.
  /// @par Example
  /// @code
  /// auto choice=dm::rl::environments::ActionSpace::kDiscrete;
  /// @endcode
  enum Kind {
    kDiscrete,   ///< Discrete integer-indexed action space.
    kContinuous, ///< Continuous vector-valued action space.
  };
  Kind               kind = kDiscrete; ///< Discrete or continuous action/reward-family tag.
  int                n    = 0;         ///< Number of legal discrete action indices.
  int                dim  = 0;         ///< Number of continuous action coordinates.
  std::vector<float> low;              ///< Owning finite continuous lower bounds.
  std::vector<float> high;             ///< Owning finite continuous upper bounds.

  /// @brief Create a discrete action space with positive action count.
  /// @param n Positive discrete action or environment count; vector pools accept1..4096.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;auto space=e::ActionSpace::Discrete(2);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  static ActionSpace Discrete(int n) {
    interface_detail::check(
        datamunge_rl_env_check_discrete_impl(n, "positive discrete action count required"));
    ActionSpace s;
    s.kind = kDiscrete;
    s.n    = n;
    return s;
  }
  /// @brief Create a continuous action space with finite increasing per-coordinate bounds.
  /// @param low Finite per-coordinate lower bounds, each strictly below its matching upper bound.
  /// @param high Matching finite per-coordinate upper bounds.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;auto space=e::ActionSpace::Continuous({-1.f},{1.f});
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  static ActionSpace Continuous(std::vector<float> low, std::vector<float> high) {
    const auto low_view = base::cview(low), high_view = base::cview(high);
    if (low.empty())
      throw std::invalid_argument("aligned continuous action bounds required");
    interface_detail::check(datamunge_rl_env_check_bounds_impl(
        low.size(), low_view, high_view, true, "aligned continuous action bounds required"));
    ActionSpace s;
    s.kind = kContinuous;
    s.dim  = static_cast<int>(low.size());
    s.low  = std::move(low);
    s.high = std::move(high);
    return s;
  }
  // A uniformly random action from this space.
  /// @brief Sample an action using the caller-owned generator; discrete sampling preserves source
  /// modulo selection.
  /// @param rng Caller-owned generator, advanced by sampling; no global RNG is used.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;auto obj=e::ActionSpace::Discrete(2);std::mt19937_64
  /// bank(1);auto action=obj.Sample(bank);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Action Sample(std::mt19937_64& rng) const {
    if (kind == kDiscrete) {
      interface_detail::check(
          datamunge_rl_env_check_discrete_impl(n, "positive action count required"));
      return Action(datamunge_rl_env_discrete_action_impl(n, rng()));
    }
    const auto space = interface_detail::native_view(*this);
    interface_detail::check(datamunge_rl_env_check_sampling_impl(space));
    std::vector<float> action(dim);
    datamunge_rl_env_sample_continuous_impl<std::mt19937_64, interface_detail::draw_uniform>(
        space, &rng, base::view(action));
    return Action(std::move(action));
  }
  /// @brief Format the action-space geometry and continuous bounds as an owning string.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Action-space bounds have incompatible geometry.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;auto obj=e::ActionSpace::Discrete(2);auto
  /// value=obj.ToString();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  std::string ToString() const {
    if (kind == kDiscrete)
      return "Discrete(" + std::to_string(n) + ")";
    interface_detail::check(datamunge_rl_env_check_bounds_impl(
        static_cast<size_t>(dim),
        base::cview(low),
        base::cview(high),
        false,
        "action space geometry"));
    std::string s = "Box(" + std::to_string(dim) + ") [";
    for (int i = 0; i < dim; ++i)
      s += (i ? ", " : "") + std::to_string(low[i]) + ".." + std::to_string(high[i]);
    return s + "]";
  }
};

inline datamunge_rl_ActionSpace interface_detail::native_view(const ActionSpace& space) {
  const auto tag = space.kind == ActionSpace::kDiscrete ? DATAMUNGE_RL_ACTION_DISCRETE
                                                        : DATAMUNGE_RL_ACTION_CONTINUOUS;
  return {tag, space.n, space.dim, base::cview(space.low), base::cview(space.high)};
}

// Validate shape and finite action values before any dynamics or RNG mutation.
/// @brief Validate action kind, dimensionality and finite values before simulation mutation.
/// @param space Declared action-space geometry.
/// @param action Action in this instance space; board actions must appear in LegalActions().
/// Continuous physics clips finite torque/throttle to bounds.
///
/// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references expire
/// at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid explicit
/// bounds/actions throw std::invalid_argument or std::out_of_range before their checked access.
/// @throws std::invalid_argument Invalid checked bounds, geometry or action.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::ValidateAction(e::ActionSpace::Discrete(2),e::Action(1));
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, StepResult
inline void ValidateAction(const ActionSpace& space, const Action& action) {
  interface_detail::check(datamunge_rl_env_validate_action_impl(
      interface_detail::native_view(space), {action.discrete, base::cview(action.continuous)}));
}
// Bound dynamic simulation allocation before conversion to container sizes.
/// @brief Check a positive bounded simulation allocation count before unsigned conversion.
/// @param count Positive allocation count.
/// @param maximum Positive upper allocation bound, default1000000.
/// @return Owning value or borrowed reference exactly as indicated by the return type;
/// observation/state units follow the owning class.
///
/// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references expire
/// at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid explicit
/// bounds/actions throw std::invalid_argument or std::out_of_range before their checked access.
/// @throws std::invalid_argument Invalid checked bounds, geometry or action.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;auto count=e::CheckedCount(8);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, StepResult
inline size_t CheckedCount(int count, int maximum = 1000000) {
  size_t size = 0;
  interface_detail::check(datamunge_rl_env_checked_count(count, maximum, &size));
  return size;
}

/// @brief Own the StepResult simulation state or interface.
///
/// This value owns its described fields; it has no global state or hidden random generator.
/// Returned owning values remain valid after the source object is destroyed. Borrowed buffers
/// require the owner to remain alive and expire when their storage changes.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::StepResult obj;
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
struct StepResult {
  Obs   obs;                ///< Owning next observation, or owning batch rows for vector stepping.
  float reward     = 0.f;   ///< Immediate Float32 reward, or one reward per vector row.
  bool  terminated = false; ///< True for MDP terminality, or one zero/one flag per vector row.
  bool  truncated  = false; ///< True for an external/time-limit end, distinct from terminality.

  /// @brief Return whether either terminal or time-limit truncation is true.
  /// @return True when terminated or truncated is set for the queried result row.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::StepResult obj;bool finished=obj.done();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  bool done() const { return terminated || truncated; }
};

/// @brief Own the Env simulation state or interface.
///
/// Instances own mutable state and a local RNG; concurrent access to one instance requires external
/// synchronization. Returned observations own their values. Reset before stepping and after done.
/// VecEnv owns its children; client calls remain serialized, while workers access distinct
/// children.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
class Env {
 public:
  /// @brief Release owned simulation resources; VecEnv first joins every worker.
  virtual ~Env() = default;
  /// @brief Return the stable human-readable simulation name.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.name();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual std::string name() const = 0;
  /// @brief Return the flattened observation width in Float32 values.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.obs_size();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual int obs_size() const = 0;
  /// @brief Return an owning copy of the discrete or continuous action space.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.action_space();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual ActionSpace action_space() const = 0;
  // Start a new episode. The seeded overload reseeds the environment's RNG
  // first, which makes the whole episode reproducible. Environments implement
  // the virtual Reset(); the public reset() wrappers are non-virtual so that
  // overriding does not hide the seeded overload.
  /// @brief Reset the episode and return an owning observation; a seed argument first reseeds the
  /// local RNG.
  /// @return Owning observation, or batch of observations, from the new episode.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// observation=obj.reset();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Obs reset() { return Reset(); }
  /// @brief Reset the episode and return an owning observation; a seed argument first reseeds the
  /// local RNG.
  /// @param seed UInt64 local generator seed; reset(seed) restarts this instance stream.
  /// @return Owning observation, or batch of observations, from the new episode.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// observation=obj.reset(1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Obs reset(uint64_t seed) {
    struct Context {
      Env& env;
      Obs  obs;
    } context{*this, {}};
    datamunge_rl_EnvOps ops{};
    ops.seed = [](void* data, uint64_t value) {
      static_cast<Context*>(data)->env.Seed(value);
      return DATAMUNGE_OK;
    };
    ops.reset = [](void* data, datamunge_cvec_f32* out) {
      auto& current = *static_cast<Context*>(data);
      current.obs   = current.env.Reset();
      *out          = base::cview(current.obs);
      return DATAMUNGE_OK;
    };
    datamunge_cvec_f32 view{};
    // This inline instantiation and its callbacks are compiled as C++.
    interface_detail::check(datamunge_rl_env_reset_seeded_impl({&context, &ops}, seed, &view));
    return std::move(context.obs);
  }
  /// @brief Advance the mutable simulation once, returning observation, reward and distinct
  /// terminal/time-limit flags.
  /// @param action Action in this instance space; board actions must appear in LegalActions().
  /// Continuous physics clips finite torque/throttle to bounds.
  /// @return Owning StepResult; vector stepping returns one owning row per environment with
  /// separate final_obs on auto-reset.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// result=obj.step(e::Action(0));
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual StepResult step(const Action& action) = 0;
  // Human-readable picture of the current state (optional).
  /// @brief Return an owning ASCII picture of the current simulation state.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.render();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual std::string render() const { return ""; }
  // A name per discrete action, or per dimension of a continuous one
  // (optional; the video overlay labels the moves with them).
  /// @brief Return owning labels for discrete actions or continuous dimensions.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.action_names();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual std::vector<std::string> action_names() const { return {}; }
  /// @brief Reseed this simulation local MT19937-64 generator without resetting its physical state.
  /// @param seed UInt64 local generator seed; reset(seed) restarts this instance stream.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env&
  /// obj=concrete;obj.reset(1);obj.Seed(1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual void Seed(uint64_t seed) = 0;
  // 0 means no time limit.
  /// @brief Return the configured time limit; zero disables time-limit truncation.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::Env& obj=concrete;obj.reset(1);auto
  /// value=obj.max_steps();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual int max_steps() const { return 0; }

 protected:
  /// @brief Reset the simulation state and per-episode counter, retaining the current local RNG
  /// stream.
  /// @return Owning initial observation for environments; board Reset mutates in place.
  virtual Obs Reset() = 0;
};

// Common plumbing: an RNG, a step counter and time-limit truncation.
/// @brief Own the EnvBase simulation state or interface.
///
/// Instances own mutable state and a local RNG; concurrent access to one instance requires external
/// synchronization. Returned observations own their values. Reset before stepping and after done.
/// VecEnv owns its children; client calls remain serialized, while workers access distinct
/// children.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase& obj=concrete;obj.reset(1);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
class EnvBase : public Env {
 public:
  /// @brief Construct EnvBase with independent owned simulation state.
  /// @param max_steps Nonnegative source time limit; zero means unlimited.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase& obj=concrete;obj.reset(1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  explicit EnvBase(int max_steps = 0) : max_steps_(max_steps) {
    interface_detail::check(datamunge_rl_env_check_limit(max_steps));
  }
  /// @brief Reseed this simulation local MT19937-64 generator without resetting its physical state.
  /// @param seed UInt64 local generator seed; reset(seed) restarts this instance stream.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase&
  /// obj=concrete;obj.reset(1);obj.Seed(1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  void Seed(uint64_t seed) override { rng_.seed(seed); }
  /// @brief Return the configured time limit; zero disables time-limit truncation.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase&
  /// obj=concrete;obj.reset(1);auto value=obj.max_steps();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  int max_steps() const override { return max_steps_; }
  /// @brief Return calls counted by the source finite-time-limit bookkeeping.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase&
  /// obj=concrete;obj.reset(1);auto value=obj.steps();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  int steps() const { return steps_; }
  /// @brief Borrow the mutable local MT19937-64 generator; external access advances the same
  /// rollout stream.
  /// @return Mutable borrowed generator reference, valid until this environment is destroyed.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::CartPole concrete;e::EnvBase&
  /// obj=concrete;obj.reset(1);auto value=obj.rng();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  std::mt19937_64& rng() { return rng_; }

 protected:
  // Call at the start of reset()/step() implementations.
  /// @brief Reset the per-episode step counter without reseeding.
  void BeginEpisode() { steps_ = 0; }
  // Returns true if the time limit is reached after this step.
  /// @brief Count one source time-limit check and report whether the configured finite limit is
  /// reached.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  bool CountStep() { return datamunge_rl_env_count_step(max_steps_, &steps_); }
  /// @brief Draw one Float32 uniform value from the local generator.
  /// @param lo Finite lower uniform/clamp endpoint.
  /// @param hi Finite upper uniform/clamp endpoint.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  float Uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng_); }
  /// @brief Draw one Float32 Gaussian value from the local generator.
  /// @param mean Finite Gaussian location in reward/observation units.
  /// @param stddev Finite nonnegative reward noise scale; zero is used for Bernoulli construction.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  float Normal(float mean, float stddev) {
    if (stddev == 0) {
      const float z = std::normal_distribution<float>(0.f, 1.f)(rng_);
      return z * 0.f + mean;
    }
    return std::normal_distribution<float>(mean, stddev)(rng_);
  }

 private:
  std::mt19937_64 rng_{0}; ///< Owned per-instance MT19937-64 state, seeded0 initially.
  int max_steps_ = 0;      ///< Configured source time limit; zero disables time-limit counting.
  int steps_ = 0; ///< Source finite-limit checks since reset; terminal short-circuits and unlimited

  ///< simulations do not count.
};

// Outcome of taking action a in state s, for environments that expose their
// model (needed by dynamic programming).
/// @brief Own the Transition simulation state or interface.
///
/// This value owns its described fields; it has no global state or hidden random generator.
/// Returned owning values remain valid after the source object is destroyed. Borrowed buffers
/// require the owner to remain alive and expire when their storage changes.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::Transition obj{1,0,0,false};
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
struct Transition {
  float prob;       ///< Transition probability mass.
  int   next_state; ///< Successor finite-state index.
  float reward;     ///< Immediate Float32 reward, or one reward per vector row.
  bool  terminal;   ///< True when this outcome reaches an MDP terminal state.
};

// A finite MDP: states are indices, observations are the index as a float.
/// @brief Own the TabularEnv simulation state or interface.
///
/// Instances own mutable state and a local RNG; concurrent access to one instance requires external
/// synchronization. Returned observations own their values. Reset before stepping and after done.
/// VecEnv owns its children; client calls remain serialized, while workers access distinct
/// children.
/// @par Example
/// @code
/// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv& obj=concrete;obj.reset(1);
/// @endcode
/// @par References
/// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/ ;
/// https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see Env, VecEnv
class TabularEnv : public EnvBase {
 public:
  using EnvBase::EnvBase;
  /// @brief Return the number of finite MDP state indices.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv&
  /// obj=concrete;obj.reset(1);auto value=obj.num_states();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual int num_states() const = 0;
  /// @brief Return the current flattened finite-state index or borrow the physical state as
  /// specified by its type.
  /// @return Current state value, or const borrowed physical-state array valid until mutation.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv&
  /// obj=concrete;obj.reset(1);auto value=obj.state();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual int state() const = 0;
  // The full transition model p(s', r | s, a), for planning methods.
  /// @brief Enumerate owning probability/reward/successor records for one finite-MDP state and
  /// action.
  /// @param s Finite MDP state index in0..num_states()-1.
  /// @param a Discrete action index or owning action vector, according to this overload.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @throws std::invalid_argument Invalid checked bounds, geometry or action.
  /// @throws std::out_of_range Checked cell, arm, action or environment index is out of range.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv&
  /// obj=concrete;obj.reset(1);auto outcomes=obj.transitions(0,1);
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  virtual std::vector<Transition> transitions(int s, int a) const = 0;
  /// @brief Return the flattened observation width in Float32 values.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv&
  /// obj=concrete;obj.reset(1);auto value=obj.obs_size();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  int obs_size() const override { return 1; }
  /// @brief Return the current finite-state index as one Float32 observation coordinate.
  /// @return Owning value or borrowed reference exactly as indicated by the return type;
  /// observation/state units follow the owning class.
  ///
  /// Mutable operations advance only this instance or caller-supplied RNG. Borrowed references
  /// expire at owner destruction; storage-changing operations invalidate borrowed buffers. Invalid
  /// explicit bounds/actions throw std::invalid_argument or std::out_of_range before their checked
  /// access. VecEnv propagates worker exceptions after all in-flight tasks finish; some children
  /// may advance.
  /// @par Example
  /// @code
  /// namespace e=dm::rl::environments;e::GridWorld concrete;e::TabularEnv&
  /// obj=concrete;obj.reset(1);auto value=obj.StateObs();
  /// @endcode
  /// @par References
  /// - Gymnasium environment API and classic-control source: https://gymnasium.farama.org/api/env/
  /// ; https://github.com/Farama-Foundation/Gymnasium/tree/main/gymnasium/envs/classic_control .
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Env, StepResult
  Obs StateObs() const { return {static_cast<float>(state())}; }
};

/// @brief Expose a borrowed C++ environment as a native operation table.
///
/// The adapter and the environment must outlive every handle returned by get() or tabular().
/// The adapter stores the owning values returned by C++ virtual methods and exposes their views
/// to the C caller. Consume a view before another operation. Serialize calls on the same adapter.
///
/// @par Example
/// @code
/// dm::rl::environments::Corridor corridor;
/// dm::rl::environments::BorrowedEnv bridge(corridor);
/// datamunge_cvec_f32 first{};
/// dm::base::check(datamunge_rl_Env_reset_seeded(bridge.get(), 7, &first));
/// @endcode
class BorrowedEnv {
 public:
  /// @brief Borrow the environment's common operations.
  /// @param env Environment that outlives the adapter.
  explicit BorrowedEnv(Env& env) noexcept : env_(env) {}

  /// @brief Borrow common and finite-state operations.
  /// @param env Tabular environment that outlives the adapter.
  explicit BorrowedEnv(TabularEnv& env) noexcept : env_(env), tabular_(&env) {}

  /// @brief Keep the address behind native handles stable.
  BorrowedEnv(const BorrowedEnv&) = delete;

  /// @brief Keep the address behind native handles stable.
  BorrowedEnv& operator=(const BorrowedEnv&) = delete;

  /// @brief Return a native handle that borrows this adapter.
  /// @return Environment handle valid until this adapter is destroyed.
  datamunge_rl_Env get() noexcept;

  /// @brief Return the common operations and the finite-state table if available.
  /// @return Native handle borrowing this adapter. The model is null for a non-tabular adapter.
  datamunge_rl_TabularEnv tabular() noexcept;

 private:
  /// @brief Reseed the wrapped environment.
  static datamunge_status seed(void* self, uint64_t value);
  /// @brief Reset the wrapped environment and retain its first observation.
  static datamunge_status reset(void* self, datamunge_cvec_f32* obs);
  /// @brief Apply an action and retain the returned observation.
  static datamunge_status
  step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* result);
  /// @brief Retain the C++ action space before borrowing its bounds.
  static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* value);
  /// @brief Get the flattened observation width.
  static datamunge_status obs_size(const void* self, int* value);
  /// @brief Get the time limit.
  static datamunge_status max_steps(const void* self, int* value);
  /// @brief Retain the environment name for the returned text view.
  static datamunge_status name(const void* self, datamunge_text* text);
  /// @brief Retain the rendering for the returned text view.
  static datamunge_status render(const void* self, datamunge_text* text);
  /// @brief Retain action labels and publish their byte views.
  static datamunge_status action_names(const void* self, datamunge_rl_ActionNames* names);
  /// @brief Get the native model's number of states.
  static datamunge_status num_states(const void* self, int* value);
  /// @brief Get the native model's current state.
  static datamunge_status state(const void* self, int* value);
  /// @brief Retain a converted row of native outcomes.
  static datamunge_status
  transitions(const void* self, int state, int action, datamunge_rl_TransitionRow* row);

  Env&                env_;               ///< Borrowed common environment.
  TabularEnv*         tabular_ = nullptr; ///< Optional borrowed finite-state environment.
  Obs                 observation_;       ///< Last reset or step observation.
  mutable ActionSpace space_;             ///< Last action-space query.
  mutable std::string text_;              ///< Last name or rendering.
  mutable std::vector<std::string>             labels_;     ///< Storage for the last action labels.
  mutable std::vector<datamunge_text>          name_views_; ///< Borrowed views of labels_.
  mutable std::vector<datamunge_rl_Transition> row_;        ///< Last tabular transition row.
};

/// @brief Shared C++ implementations for native environment adapters.
namespace interface_detail {

/// @brief Copy a native Float32 view into the C++ API's contiguous owning storage.
Obs copy_coordinates(datamunge_cvec_f32 values);

/// @brief Copy a validated native text view into an owning string.
std::string copy_text(datamunge_text text);

/// @brief Forward the common virtual environment methods through the native interface.
template<class Base>
class NativeEnvAdapter : public Base {
 public:
  /// @brief Borrow a native environment and its operation table.
  explicit NativeEnvAdapter(datamunge_rl_Env env) noexcept : env_(env) {}

  /// @brief Copy the native environment name.
  std::string name() const override {
    datamunge_text text{};
    check(datamunge_rl_Env_name(env_, &text));
    return copy_text(text);
  }

  /// @brief Query the native observation width.
  int obs_size() const override {
    int size = 0;
    check(datamunge_rl_Env_obs_size(env_, &size));
    return size;
  }

  /// @brief Copy the native action descriptor and its bounds.
  ActionSpace action_space() const override {
    datamunge_rl_ActionSpace space{};
    check(datamunge_rl_Env_action_space(env_, &space));
    ActionSpace result;
    result.kind = space.kind == DATAMUNGE_RL_ACTION_DISCRETE ? ActionSpace::kDiscrete
                                                             : ActionSpace::kContinuous;
    result.n    = space.n;
    result.dim  = space.dim;
    result.low  = copy_coordinates(space.low);
    result.high = copy_coordinates(space.high);
    return result;
  }

  /// @brief Send an action to the native simulation and return an owning step result.
  StepResult step(const Action& action) override {
    datamunge_rl_StepResult result{};
    check(datamunge_rl_Env_step(env_, {action.discrete, base::cview(action.continuous)}, &result));
    return {copy_coordinates(result.obs), result.reward, result.terminated, result.truncated};
  }

  /// @brief Copy the current native rendering.
  std::string render() const override {
    datamunge_text text{};
    check(datamunge_rl_Env_render(env_, &text));
    return copy_text(text);
  }

  /// @brief Copy the native action labels in their original order.
  std::vector<std::string> action_names() const override {
    datamunge_rl_ActionNames names{};
    check(datamunge_rl_Env_action_names(env_, &names));
    std::vector<std::string> result;
    result.reserve(names.size);
    for (size_t i = 0; i < names.size; ++i)
      result.push_back(copy_text(names.data[i]));
    return result;
  }

  /// @brief Reseed the native simulation without resetting its episode.
  void Seed(uint64_t seed) override { check(datamunge_rl_Env_seed(env_, seed)); }

  /// @brief Query the native time limit.
  int max_steps() const override {
    int limit = 0;
    check(datamunge_rl_Env_max_steps(env_, &limit));
    return limit;
  }

 protected:
  /// @brief Reset the native simulation and copy its first observation.
  Obs Reset() override {
    datamunge_cvec_f32 obs{};
    check(datamunge_rl_Env_reset(env_, &obs));
    return copy_coordinates(obs);
  }

 private:
  datamunge_rl_Env env_; ///< Borrowed native simulation and operation table.
};

} // namespace interface_detail

/// @brief Present a borrowed native simulation as a C++ environment.
///
/// Keep the native context and operation table alive for the lifetime of this object.
/// Observation, action-space and text results are owning C++ copies.
///
/// @par Example
/// @code
/// dm::rl::environments::Corridor corridor;
/// dm::rl::environments::BorrowedEnv bridge(corridor);
/// dm::rl::environments::NativeEnv env(bridge.get());
/// auto first = env.reset(7);
/// @endcode
class NativeEnv final : public interface_detail::NativeEnvAdapter<Env> {
 public:
  /// @brief Borrow a native simulation.
  explicit NativeEnv(datamunge_rl_Env env) noexcept : NativeEnvAdapter(env) {}
};

/// @brief Present a borrowed native finite-state simulation as a C++ tabular environment.
///
/// The native context owns the active random stream and time-limit bookkeeping. The inherited
/// EnvBase counter and engine are separate from that context.
///
/// @par Example
/// @code
/// dm::rl::environments::GridWorld grid;
/// dm::rl::environments::BorrowedEnv bridge(grid);
/// dm::rl::environments::NativeTabularEnv env(bridge.tabular());
/// auto first = env.reset(7);
/// auto outcomes = env.transitions(env.state(), 0);
/// @endcode
class NativeTabularEnv final : public interface_detail::NativeEnvAdapter<TabularEnv> {
 public:
  /// @brief Borrow a native simulation and its finite-state model.
  explicit NativeTabularEnv(datamunge_rl_TabularEnv env) noexcept
      : NativeEnvAdapter(env.env), model_(env) {}

  /// @brief Query the model's state count.
  int num_states() const override;

  /// @brief Query the model's current state.
  int state() const override;

  /// @brief Copy the model's ordered outcomes for one state and action.
  std::vector<Transition> transitions(int state, int action) const override;

 private:
  datamunge_rl_TabularEnv model_; ///< Borrowed native simulation and finite-state operations.
};

} // namespace datamunge::rl::environments
