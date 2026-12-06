#pragma once
/// @file bootstrapped_returns.hpp
/// @brief Source Float32 GAE with separate next-state bootstrap and reset trace boundaries.
#include <datamunge/rl/bootstrapped_returns.h>

#include <cmath>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>
#include <vector>
namespace datamunge::rl::returns {
/// @brief Compute source Float32 GAE with explicit next-state bootstraps and trace boundaries.
///
/// delta=r+gamma*bootstrap-value, then A=delta+gamma*lambda*(1-done)*next_A. A time limit may keep
/// a nonzero bootstrap while still cutting the trace. No graph, objective, optimizer or collection
/// is retained; Float32 operation order matches source.
///
/// @param rewards Finite per-transition rewards, copied only into output arithmetic.
/// @param values Finite pre-action value predictions, same length.
/// @param bootstraps Finite actual next-state values, same length; caller supplies0 for physical
/// terminals.
/// @param done Binary terminal-or-time-limit boundaries, same length; cuts recurrence across reset.
/// @param gamma Finite discount in[0,1].
/// @param lambda Finite trace decay in[0,1].
/// @return Owned advantages and value targets in chronological order; empty input yields two empty
/// vectors.
/// @throws std::invalid_argument Shape, coefficients, value finiteness or boundary masks are
/// invalid.
/// @par Example
/// @code
/// auto result=dm::rl::returns::NativeGae({1,2},{.5f,.5f},{.5f,4},{0,1},.9f,.95f);
/// @endcode
/// @par References
/// - Schulman et al. (2016), Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438 .
/// @see Gae()
inline std::pair<std::vector<float>, std::vector<float>> NativeGae(
    const std::vector<float>& rewards,
    const std::vector<float>& values,
    const std::vector<float>& bootstraps,
    const std::vector<float>& done,
    float                     gamma,
    float                     lambda) {
  if (!datamunge_rl_native_gae_options(
          rewards.size(), values.size(), bootstraps.size(), done.size(), gamma, lambda))
    throw std::invalid_argument(DATAMUNGE_RL_GAE_OPTIONS_ERROR);
  std::vector<float> advantages(rewards.size()), targets(rewards.size());
  if (!datamunge_rl_native_gae_scan(
          base::cview(rewards),
          base::cview(values),
          base::cview(bootstraps),
          base::cview(done),
          gamma,
          lambda,
          base::view(advantages),
          base::view(targets)))
    throw std::invalid_argument(DATAMUNGE_RL_GAE_SAMPLE_ERROR);
  return {std::move(advantages), std::move(targets)};
}

} // namespace datamunge::rl::returns
