#pragma once
/// @file off_policy.hpp
/// @brief Explicit span-based Retrace and V-trace target calculations, without replay or learner
/// state.
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/off_policy.h>
/// @brief Explicit off-policy target algebra; callers own trajectories, replay and every learner
/// loop.
namespace datamunge::rl::off_policy {
/// @brief Internal finite sequence/span validation.
namespace detail {

/// @brief Validate a bounded finite reward sequence and binary terminality.
///
/// @param reward At most16million finite Float32 entries.
/// @param done Aligned binary flags; time-limit truncation uses0.
/// @param gamma Finite discount in[0,1].
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par References
/// - Kapturowski et al. (2019), Recurrent Experience Replay,
/// https://openreview.net/forum?id=r1lyTjAqYX; Sutton and Barto (2018),
/// http://incompleteideas.net/book/the-book-2nd.html .
inline void Sequence(std::span<const float> reward, std::span<const float> done, float gamma) {
  if (const auto* error = datamunge_rl_off_policy_sequence_error(base::cview(reward), base::cview(done), gamma))
    throw std::invalid_argument(error);
}

/// @brief Validate finite caller-borrowed Float32 entries.
///
/// @param x Span valid for this call; empty allowed.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par References
/// - Kapturowski et al. (2019), Recurrent Experience Replay,
/// https://openreview.net/forum?id=r1lyTjAqYX; Sutton and Barto (2018),
/// http://incompleteideas.net/book/the-book-2nd.html .
inline void Finite(std::span<const float> x) {
  if (const auto* error = datamunge_rl_off_policy_finite_error(base::cview(x)))
    throw std::invalid_argument(error);
}
} // namespace detail

/// @brief Compute the source clipped-importance Retrace targets for one trajectory.
///
/// rho_bar=min(1,pi_taken/max(mu_taken,1e-8)). Terminality zeros the backward bootstrap.
/// Rows are range-checked but normalization is caller-owned. Spans are borrowed only during the
/// call. No graph to host inputs, RNG, replay mutation or learner state is retained.
///
/// @param rewards Finite Float32[T], T at most16million, possibly empty.
/// @param done Binary actual-terminal flags[T].
/// @param actions Discrete indices[T], each in[0,A).
/// @param behavior Behavior action probabilities[T*A], finite in[0,1]; chosen denominators floored
/// at1e-8.
/// @param probability Target action probabilities[(T+1)*A], finite in[0,1].
/// @param q Finite target/current Q values[(T+1)*A], same row-major layout.
/// @param value Finite state expectations[T+1], final entry is bootstrap.
/// @param A Action count in[1,4096]; (T+1)*A at most64million.
/// @param gamma Finite discount in[0,1].
/// @return Owning Float32 target Q returns[T], source backward accumulation order.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// auto
/// target=dm::rl::off_policy::Retrace(std::vector<float>{1},std::vector<float>{1},std::vector<int>{0},std::vector<float>{1},std::vector<float>{1,1},std::vector<float>{0,0},std::vector<float>{0,0},1,.9f);
/// @endcode
/// @par References
/// - Munos et al. (2016), https://arxiv.org/abs/1606.02647; Wang et al. (2017),
/// https://arxiv.org/abs/1611.01224 .
/// @see VTrace()
inline std::vector<float> Retrace(
    std::span<const float> rewards,
    std::span<const float> done,
    std::span<const int>   actions,
    std::span<const float> behavior,
    std::span<const float> probability,
    std::span<const float> q,
    std::span<const float> value,
    int                    A,
    float                  gamma) {
  const auto r = base::cview(rewards), d = base::cview(done);
  const auto a = base::cview(actions);
  const auto mu = base::cview(behavior), pi = base::cview(probability);
  const auto target_q = base::cview(q), v = base::cview(value);
  if (const auto* error = datamunge_rl_retrace_error(r, d, a, mu, pi, target_q, v, A, gamma))
    throw std::invalid_argument(error);
  std::vector<float> targets(rewards.size());
  datamunge_rl_retrace_scan(r, d, a, mu, pi, target_q, v, static_cast<std::size_t>(A), gamma, base::view(targets));
  return targets;
}
/// @brief Owning source-rounded V-trace value and policy-gradient targets.
struct VTracePath {
  std::vector<float> values;     ///< Corrected state values[T+1], final entry is caller bootstrap.
  std::vector<float> advantages; ///< Truncated-importance policy-gradient advantages[T].
};

/// @brief Compute source V-trace corrected values and policy-gradient advantages.
///
/// Uses rho_bar=c_bar=1, rho=min(1,exp(logp_pi-logp_behavior)) with Float32 source ordering.
/// Corrected values recurse backward; advantages use the next corrected value. Extreme finite log
/// ratios may overflow exp to infinity before min clips it to1, as in the source. No RNG, autograd
/// host path, actor scheduling, FIFO queue, parameter synchronization or learner loop is hidden
/// here.
///
/// @param logp_pi Finite learner chosen-action log-probabilities[T].
/// @param value Finite pre-step/bootstrap values[T+1].
/// @param rewards Finite rewards[T], T at most16million, possibly empty.
/// @param done Binary actual-terminal flags[T].
/// @param logp_behavior Finite recorded behavior chosen-action log-probabilities[T].
/// @param gamma Finite discount in[0,1].
/// @return Owning corrected values[T+1] and advantages[T]; inputs unchanged.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// auto
/// target=dm::rl::off_policy::VTrace(std::vector<float>{0},std::vector<float>{0,0},std::vector<float>{1},std::vector<float>{1},std::vector<float>{0},.9f);
/// @endcode
/// @par References
/// - Espeholt et al. (2018), IMPALA, https://arxiv.org/abs/1802.01561 .
/// @see Retrace()
inline VTracePath VTrace(
    std::span<const float> logp_pi,
    std::span<const float> value,
    std::span<const float> rewards,
    std::span<const float> done,
    std::span<const float> logp_behavior,
    float                  gamma) {
  const auto pi = base::cview(logp_pi), v = base::cview(value), r = base::cview(rewards);
  const auto d = base::cview(done), mu = base::cview(logp_behavior);
  if (const auto* error = datamunge_rl_v_trace_error(pi, v, r, d, mu, gamma))
    throw std::invalid_argument(error);
  VTracePath path{std::vector<float>(value.size()), std::vector<float>(rewards.size())};
  datamunge_rl_v_trace_scan(pi, v, r, d, mu, gamma, base::view(path.values), base::view(path.advantages));
  return path;
}
} // namespace datamunge::rl::off_policy
