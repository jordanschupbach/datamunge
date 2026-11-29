#pragma once
/// @file normality_plots.hpp
/// @brief Normal QQ plot with a simultaneous envelope and the normality test results.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace datamunge::stats {

/// @brief Simultaneous envelope for a standardized normal QQ plot.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 30; ++i) x.push_back(dm::random::normal_quantile((i - 0.375) / 30.25));
/// const auto e = dm::stats::normal_qq_envelope(x);
/// std::println("{}", e.outside); // 0
/// @endcode
/// @see normal_qq_envelope(), plot_normality()
struct NormalQqEnvelope {
    std::vector<double> theoretical;  ///< Normal quantiles at Blom positions (i − 3/8)/(n + 1/4).
    std::vector<double> sample;       ///< Sorted standardized sample (x − x̄)/s.
    std::vector<double> lower;        ///< Lower envelope for each order statistic.
    std::vector<double> upper;        ///< Upper envelope for each order statistic.
    double pointwise_level{};         ///< Pointwise coverage of each envelope interval.
    std::size_t outside{};            ///< Number of sample points outside the envelope.
    double coverage{};                ///< Estimated simultaneous coverage (below the requested level when
                                      ///< too few simulations reach it; then increase them).
};

/// @brief Simultaneous envelope for the standardized normal QQ plot by simulation.
///
/// Simulates `simulations` standard normal samples of size n, standardizes each with its own mean
/// and standard deviation (as the data are), and sorts it. For each order statistic the envelope
/// is the k-th smallest and k-th largest simulated value. The depth k is the largest integer for
/// which at least a fraction `confidence` of a second, independent set of `simulations` samples
/// lie entirely inside the envelope; calibrating on the samples that built the envelope would
/// overstate its coverage, increasingly so for large n and few simulations. When even k = 1 falls
/// short of the level (few simulations, large n), `coverage` reports the coverage attained. The
/// whole sample therefore falls inside with probability about `confidence` under normality,
/// unlike pointwise bands, which a normal sample crosses somewhere far more often.
/// @param sample At least 3 finite observations, not all equal.
/// @param confidence Simultaneous level in (0, 1).
/// @param simulations Simulated samples (at least 99).
/// @param seed Random seed.
/// @return The envelope.
/// @throws std::invalid_argument For fewer than 3, nonfinite or constant observations, a level
///         outside (0, 1) or fewer than 99 simulations.
/// @par Example
/// @code
/// const auto e = dm::stats::normal_qq_envelope({-1.2, -0.4, 0.1, 0.3, 1.5});
/// std::println("{}", e.lower.size()); // 5
/// @endcode
/// @par References
/// - S. Aldor-Noiman, L. D. Brown, A. Buja, W. Rolke and R. A. Stine (2013). "The power to see:
///   a new graphical test of normality". *The American Statistician* 67(4), 249-260.
///   doi:10.1080/00031305.2013.847865
/// @see plot_normality()
[[nodiscard]] NormalQqEnvelope normal_qq_envelope(const std::vector<double>& sample, double confidence = 0.95,
                                                  std::size_t simulations = 2000, std::uint64_t seed = 1);

/// @brief Normality-test display: the standardized normal QQ plot with the simultaneous envelope
/// of normal_qq_envelope(), points outside it in red with their count in the lower right (and the
/// attained coverage when the simulations cannot reach the requested level), and
/// Shapiro–Wilk and Anderson–Darling results in the subtitle.
///
/// The Shapiro–Wilk test (n ≤ 5000) and the Anderson–Darling test with estimated mean and
/// variance (Monte Carlo p-value with the same number of simulations) are shown. The envelope is
/// itself a graphical test at level 1 − confidence: the sample is consistent with normality at
/// that level when no point leaves it.
/// @param sample At least 3 finite observations, not all equal.
/// @param confidence Simultaneous envelope level in (0, 1).
/// @param simulations Simulated samples for the envelope and the Anderson–Darling p-value.
/// @param seed Random seed.
/// @return The plot.
/// @throws std::invalid_argument As normal_qq_envelope().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_normality({-1.2, -0.4, 0.1, 0.3, 1.5, 0.7, -0.9, 0.2});
/// std::println("{}", p.title_text()); // Normal Q-Q plot
/// @endcode
/// @par References
/// - S. S. Shapiro and M. B. Wilk (1965). "An analysis of variance test for normality (complete
///   samples)". *Biometrika* 52(3-4), 591-611. doi:10.1093/biomet/52.3-4.591
/// - S. Aldor-Noiman et al. (2013). "The power to see: a new graphical test of normality". *The
///   American Statistician* 67(4), 249-260. doi:10.1080/00031305.2013.847865
/// @see normal_qq_envelope(), shapiro_wilk_test(), anderson_darling_normal_test()
[[nodiscard]] graphics::RPlot plot_normality(const std::vector<double>& sample, double confidence = 0.95,
                                             std::size_t simulations = 2000, std::uint64_t seed = 1);

} // namespace datamunge::stats
