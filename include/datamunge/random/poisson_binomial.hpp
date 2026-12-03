#pragma once

/// @file poisson_binomial.hpp
/// @brief Numerical distribution of a count of independent Bernoulli events with unequal probabilities.

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/distributions.h>
#include <datamunge/random/distributions.hpp>
#include <numeric>
#include <vector>

namespace datamunge::random {

/// @brief Count distribution for independent Bernoulli trials with specified success probabilities.
///
/// Computes the probability mass by convolving one Bernoulli distribution per
/// stochastic trial. With m probabilities strictly between zero and one, setup
/// costs O(m²) time and O(m) storage after reading the input. Trials fixed at zero
/// or one only affect the support. The empty sequence gives the point mass at zero.
/// @par Example
/// @code
/// const dm::random::PoissonBinomial count({.25, .75});
/// std::print("{:.3f}\n", count.pmf(1)); // 0.625
/// @endcode
/// @par References
/// - https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson_binom.html
/// @see binomial_pdf()
class PoissonBinomial {
public:
  /// @brief Constructs the Poisson-binomial probability mass table.
  /// @param probabilities One finite success probability in [0,1] per independent trial.
  /// @throws std::invalid_argument A probability is outside [0,1] or is NaN.
  /// @par Example
  /// @code
  /// const dm::random::PoissonBinomial fixed({0, 1});
  /// std::print("{:.0f}\n", fixed.pmf(1)); // 1
  /// @endcode
  explicit PoissonBinomial(const std::vector<double>& probabilities) : mass_(probabilities.size() + 1), minimum_(0) {
    std::size_t size = 0;
    base::check(datamunge_random_poisson_binomial_init(probabilities.data(), probabilities.size(), mass_.data(), &size,
                                                       &minimum_, &total_));
    mass_.resize(size);
  }

  /// @brief Returns the probability of exactly k successes in O(1) time.
  /// @param k Number of successes.
  /// @return Probability mass, zero outside the support.
  /// @par Example
  /// @code
  /// std::print("{:.3f}\n", dm::random::PoissonBinomial({.25, .75}).pmf(2)); // 0.188
  /// @endcode
  [[nodiscard]] double pmf(std::size_t k) const noexcept {
    return datamunge_random_poisson_binomial_pmf(mass_.data(), mass_.size(), minimum_, total_, k);
  }

  /// @brief Returns the inclusive lower or strict upper tail, summing the requested tail directly.
  /// @param k Number of successes.
  /// @param lower_tail True for P(X <= k), otherwise P(X > k), default true.
  /// @return Requested tail probability.
  /// @par Example
  /// @code
  /// const dm::random::PoissonBinomial count({.25, .75});
  /// std::print("{:.4f}\n", count.cdf(1, false)); // 0.1875
  /// @endcode
  [[nodiscard]] double cdf(std::size_t k, bool lower_tail = true) const noexcept {
    return datamunge_random_poisson_binomial_cdf(mass_.data(), mass_.size(), minimum_, total_, k, lower_tail ? 1 : 0);
  }

  /// @brief Selects the first supported count whose CDF reaches the probability.
  /// @param probability Cumulative probability in [0,1].
  /// @return Count quantile, including the support endpoints for zero and one.
  /// @throws std::invalid_argument Invalid cumulative probability.
  /// @par Example
  /// @code
  /// std::print("{}\n", dm::random::PoissonBinomial({.25, .75}).quantile(.5)); // 1
  /// @endcode
  [[nodiscard]] std::size_t quantile(double probability) const {
    std::size_t value = 0;
    base::check(datamunge_random_poisson_binomial_quantile(mass_.data(), mass_.size(), minimum_, total_, probability,
                                                           &value));
    return value;
  }

private:
  std::vector<long double> mass_; ///< Mass entries indexed from the smallest possible count.
  std::size_t minimum_;           ///< Count of trials with probability exactly one.
  long double total_;            ///< Sum of the numerically convolved masses.
};

} // namespace datamunge::random
