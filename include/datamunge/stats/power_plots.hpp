#pragma once
/// @file power_plots.hpp
/// @brief Power curves against effect size and sample size, as curves and as a contour map, for
/// any power function.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Power of a design as a function of the effect size and the sample size.
using PowerFunction = std::function<double(double effect, std::size_t n)>;

/// @brief Power curves (left) and a power contour map (right).
///
/// The left panel draws power against the effect for each sample size in `sample_sizes`, each
/// labelled above the point where it reaches power 0.95, with a red line at the target power; at
/// zero effect, power equals the test size. The right
/// panel colours power over a grid of sample sizes from the smallest to the largest of
/// `sample_sizes` and effects over `effects`, with contours at 0.5, the target (red, thicker)
/// and 0.95; read along a contour, it gives every (n, effect) pair with that power. Any design
/// with a power function can be drawn, for example one_sample_t_test_power() or a simulation.
/// @param power Power function.
/// @param effects Increasing effect grid (at least two values).
/// @param sample_sizes Increasing sample sizes for the curves (at least two).
/// @param target Target power in (0, 1).
/// @param effect_label Axis label for the effect.
/// @param n_label Axis label for the sample size.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For too short or non-increasing grids, a target outside (0, 1),
///         or a power value outside [0, 1].
/// @par Example
/// @code
/// const auto l = dm::stats::plot_power([](double d, std::size_t n) { return dm::stats::one_sample_t_test_power(n, d); },
///                                      {0, 0.25, 0.5, 0.75, 1}, {10, 20, 40});
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - J. Cohen (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Lawrence
///   Erlbaum. doi:10.4324/9780203771587
/// @see one_sample_t_test_power(), pooled_t_test_power(), two_proportion_power()
[[nodiscard]] graphics::RLayout plot_power(const PowerFunction& power, const std::vector<double>& effects,
                                           const std::vector<std::size_t>& sample_sizes, double target = 0.8,
                                           const std::string& effect_label = "Standardized effect",
                                           const std::string& n_label = "Sample size");

} // namespace datamunge::stats
