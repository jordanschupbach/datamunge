#pragma once
/// @file bandit_selection.hpp
/// @brief Explicit-source epsilon/UCB/Gaussian/Beta arm selection, with caller-owned statistics and
/// RNG.
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/bandit_selection.h>
namespace datamunge::rl::foundations {
/// @brief Internal validation for explicit native RL mathematical components.
namespace selection_detail {

/// @brief Validate finite nonempty arm statistics.
///
/// @param values Caller statistics.
/// @param nonnegative Also require each statistic nonnegative.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par References
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
inline void Values(const std::vector<float>& values, bool nonnegative = false) {
  if (const auto* error = datamunge_rl_bandit_values_error(base::cview(values), nonnegative))
    throw std::invalid_argument(error);
}

/// @brief Validate aligned, incrementable arm counts.
///
/// @param counts Caller visit counts.
/// @param size Required arm count.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par References
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
inline void Counts(const std::vector<int>& counts, size_t size) {
  if (const auto* error = datamunge_rl_bandit_counts_error(base::cview(counts), size))
    throw std::invalid_argument(error);
}
} // namespace selection_detail

/// @brief Select a bandit arm using the original Float32 epsilon draw.
///
/// @param q Nonempty finite estimates; ties choose the first arm.
/// @param eps Finite exploration probability in[0,1].
/// @param rng Caller-owned engine, advanced even at epsilon0; exploration consumes a raw modulo
/// draw.
/// @return Selected index; statistics unchanged.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// std::mt19937_64 rng(1);auto arm=f::BanditEpsilonGreedy({0,1},0,rng);
/// @endcode
/// @par References
/// - Sutton and Barto, Reinforcement Learning, second edition, Chapter2
/// (http://incompleteideas.net/book/the-book-2nd.html).
/// @see UcbArm()
inline int BanditEpsilonGreedy(const std::vector<float>& q, float eps, std::mt19937_64& rng) {
  selection_detail::Values(q);
  if (!(eps >= 0 && eps <= 1))
    throw std::invalid_argument(DATAMUNGE_RL_BANDIT_EPSILON_ERROR);
  const auto draw = std::uniform_real_distribution<float>(0, 1)(rng);
  if (datamunge_rl_bandit_explores(draw, eps))
    return datamunge_rl_bandit_exploration_arm(rng(), q.size());
  return datamunge_rl_bandit_greedy_arm(base::cview(q));
}

/// @brief Select an upper-confidence-bound arm without updating statistics.
///
/// Visited score is q+c*sqrt(log(t+1)/n). No RNG is consumed.
/// Infinity replaces the legacy finite score sentinel to handle extreme finite estimates.
///
/// @param n Aligned nonnegative visits, each below INT_MAX.
/// @param q Nonempty finite estimates.
/// @param t Zero-based total step in[0,INT_MAX).
/// @param c Finite nonnegative confidence scale.
/// @return First maximizing index; unvisited arms have positive-infinite scores.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// auto arm=f::UcbArm({0,0},{0,0},0,2);
/// @endcode
/// @par References
/// - Sutton and Barto, Reinforcement Learning, second edition, Chapter2
/// (http://incompleteideas.net/book/the-book-2nd.html).
/// @see BanditEpsilonGreedy()
#if defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline int UcbArm(const std::vector<int>& n, const std::vector<float>& q, int t, float c) {
  selection_detail::Values(q);
  selection_detail::Counts(n, q.size());
  if (!datamunge_rl_bandit_ucb_valid(t, c))
    throw std::invalid_argument(DATAMUNGE_RL_BANDIT_UCB_ERROR);
  return datamunge_rl_bandit_ucb_arm(base::cview(n), base::cview(q), t, c);
}

/// @brief Sample independent unit-variance Gaussian arm posteriors.
///
/// Prior mean0 precision1; posterior mean=sum/(n+1), standard deviation=1/sqrt(n+1).
///
/// @param n Nonnegative visits below INT_MAX, aligned with sum.
/// @param sum Nonempty finite reward sums.
/// @param rng Caller engine; one fresh Float32 normal distribution per arm, in index order.
/// @return First maximizing posterior draw index; statistics unchanged.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// std::mt19937_64 rng(1);auto arm=f::ThompsonGaussianArm({0,1},{0,1},rng);
/// @endcode
/// @par References
/// - Sutton and Barto, Reinforcement Learning, second edition, Chapter2
/// (http://incompleteideas.net/book/the-book-2nd.html).
/// @see ThompsonBetaArm()
inline int ThompsonGaussianArm(
    const std::vector<int>&   n,
    const std::vector<float>& sum,
    std::mt19937_64&          rng) {
  const auto visits = base::cview(n);
  const auto sums = base::cview(sum);
  if (const auto* error = datamunge_rl_bandit_statistics_error(visits, sums))
    throw std::invalid_argument(error);
  const auto normal = +[](void* user, float mean, float sd) {
    return std::normal_distribution<float>(mean, sd)(*static_cast<std::mt19937_64*>(user));
  };
  const datamunge_rl_BanditDraws draws{&rng, nullptr, nullptr, normal, nullptr};
  return datamunge_rl_bandit_gaussian_arm(visits, sums, &draws);
}

/// @brief Sample independent Bernoulli Beta posteriors through Gamma draws.
///
/// Uses a uniform Beta(1,1) prior. Fractional caller counts are accepted; no observations are
/// recorded here.
///
/// @param wins Nonempty finite nonnegative success counts.
/// @param losses Aligned finite nonnegative failure counts.
/// @param rng Caller engine; fresh Gamma(wins+1,1), then Gamma(losses+1,1) per arm.
/// @return First maximizing x/(x+y) index; statistics unchanged.
/// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
/// invalid.
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// std::mt19937_64 rng(1);auto arm=f::ThompsonBetaArm({0,1},{1,0},rng);
/// @endcode
/// @par References
/// - Sutton and Barto, Reinforcement Learning, second edition, Chapter2
/// (http://incompleteideas.net/book/the-book-2nd.html).
/// @see ThompsonGaussianArm()
inline int ThompsonBetaArm(
    const std::vector<float>& wins,
    const std::vector<float>& losses,
    std::mt19937_64&          rng) {
  const auto beta_wins = base::cview(wins);
  const auto beta_losses = base::cview(losses);
  if (const auto* error = datamunge_rl_bandit_beta_error(beta_wins, beta_losses))
    throw std::invalid_argument(error);
  const auto gamma = +[](void* user, float shape) {
    return std::gamma_distribution<float>(shape, 1.f)(*static_cast<std::mt19937_64*>(user));
  };
  const datamunge_rl_BanditDraws draws{&rng, nullptr, nullptr, nullptr, gamma};
  return datamunge_rl_bandit_beta_arm(beta_wins, beta_losses, &draws);
}

} // namespace datamunge::rl::foundations
