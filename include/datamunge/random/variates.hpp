#pragma once

/// @file variates.hpp
/// @brief Gamma and chi-square random variates for samplers that need them (posterior draws, imputation).

#include <datamunge/random/random.hpp>

#include <cstddef>

namespace datamunge::random {

/// @brief Draws a gamma variate with the given shape and scale (Marsaglia–Tsang).
/// @param rng Random generator.
/// @param shape Positive shape.
/// @param scale Positive scale (mean = shape * scale).
/// @return A gamma(shape, scale) draw.
/// @throws std::invalid_argument If shape or scale is not positive and finite.
/// @par Example
/// @code
/// dm::random::SplitMix64 rng(3);
/// std::println("{}", dm::random::gamma_variate(rng, 2.5, 2.0) > 0); // true
/// @endcode
/// @par References
/// - G. Marsaglia and W. W. Tsang (2000). "A simple method for generating gamma variables." ACM
///   Transactions on Mathematical Software 26(3), 363-372. doi:10.1145/358407.358414
/// @see chi_squared_variate()
[[nodiscard]] double gamma_variate(RandomGenerator& rng, double shape, double scale = 1.0);

/// @brief Draws a chi-square variate, a gamma(df / 2, 2) draw.
/// @param rng Random generator.
/// @param df Positive degrees of freedom (need not be an integer).
/// @return A chi-square(df) draw.
/// @throws std::invalid_argument If df is not positive and finite.
/// @par Example
/// @code
/// dm::random::SplitMix64 rng(3);
/// std::println("{}", dm::random::chi_squared_variate(rng, 4) > 0); // true
/// @endcode
/// @see gamma_variate()
[[nodiscard]] double chi_squared_variate(RandomGenerator& rng, double df);

/// @brief Draws a binomial(trials, probability) count, exactly for every trial count.
///
/// Knuth's beta splitting halves the trials through Beta order-statistic draws until at most
/// 64 remain, then counts successes by geometric gaps. Equal engine states give equal draws on
/// every platform (unlike std::binomial_distribution).
/// @param rng Random generator.
/// @param trials Number of trials.
/// @param probability Success probability in [0, 1].
/// @return Number of successes in [0, trials].
/// @throws std::invalid_argument If probability is outside [0, 1].
/// @par Example
/// @code
/// dm::random::SplitMix64 rng(3);
/// std::println("{}", dm::random::binomial_variate(rng, 10, 1.0)); // 10
/// @endcode
/// @par References
/// - D. E. Knuth (1997). The Art of Computer Programming, Vol. 2, 3rd ed., section 3.4.1.
/// @see gamma_variate()
[[nodiscard]] std::size_t binomial_variate(RandomGenerator& rng, std::size_t trials, double probability);

} // namespace datamunge::random
