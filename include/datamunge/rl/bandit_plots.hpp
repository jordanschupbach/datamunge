#pragma once
/// @file bandit_plots.hpp
/// @brief Multi-armed bandit figures from plain numbers: cumulative regret across seeds, pull counts
///        per arm, and each arm's estimate with its confidence or posterior bounds.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::rl {

/// @brief Per-step regret of one bandit method over several seeds.
struct RegretCurve {
  std::string name;                         ///< Legend name.
  std::vector<std::vector<double>> regret;  ///< regret[seed][step]: best mean minus the pulled arm's mean.
};

/// @brief Draws the mean cumulative regret across seeds with a band of ±1 standard error.
/// @param curves Methods; all seeds of all methods must have the same number of steps.
/// @param title Title.
/// @return The plot; the subtitle gives each method's final mean cumulative regret.
/// @throws std::invalid_argument For no curves, no seeds, or ragged or empty seeds.
/// @par Example
/// @code
/// const auto p = dm::rl::plot_cumulative_regret({{"greedy", {{1, 1, 0}, {1, 0, 0}}}});
/// std::println("{}", p.subtitle_text()); // after 3 steps: greedy 1.5
/// @endcode
/// @par References
/// - T. Lattimore and C. Szepesvári (2020). Bandit Algorithms. Cambridge University Press, ch. 4.
[[nodiscard]] graphics::RPlot plot_cumulative_regret(const std::vector<RegretCurve>& curves, const std::string& title = "Cumulative regret");

/// @brief Draws how often each method pulled each arm, as grouped bars of the share of pulls.
/// @param arm_names One name per arm.
/// @param methods (method name, pull count per arm) per method.
/// @param best_arm Index of the best arm, marked on the axis with "*"; out of range for none.
/// @param title Title.
/// @return The plot.
/// @throws std::invalid_argument For no arms or methods, mismatched counts, negative counts or a
///         method with no pulls.
/// @par Example
/// @code
/// const auto p = dm::rl::plot_arm_pulls({"a", "b"}, {{"m", {3, 1}}}, 0);
/// std::println("{}", p.y_label_text()); // share of pulls
/// @endcode
[[nodiscard]] graphics::RPlot plot_arm_pulls(const std::vector<std::string>& arm_names,
                                             const std::vector<std::pair<std::string, std::vector<double>>>& methods,
                                             std::size_t best_arm = std::numeric_limits<std::size_t>::max(),
                                             const std::string& title = "Arm pulls");

/// @brief One arm's estimate and bounds.
struct ArmEstimate {
  std::string name;                                         ///< Arm name.
  double estimate{0};                                       ///< Point estimate (sample or posterior mean).
  double lower{0};                                          ///< Lower bound.
  double upper{0};                                          ///< Upper bound (e.g. the UCB index).
  double pulls{0};                                          ///< Pulls, written beside the arm.
  double true_mean{std::numeric_limits<double>::quiet_NaN()};  ///< Known mean, marked when finite.
};

/// @brief Draws each arm's estimate as a point with its interval, the true mean (when known) as a
///        cross, and the pull count above the interval.
/// @param arms Arms.
/// @param title Title.
/// @param bound_label What the interval is (for the subtitle), e.g. "UCB index" or "95% posterior".
/// @return The plot; the subtitle names the arm with the highest upper bound and the highest estimate.
/// @throws std::invalid_argument For no arms, non-finite values, or lower > estimate > upper ordering broken.
/// @par Example
/// @code
/// const auto p = dm::rl::plot_arm_estimates({{"a", 0.5, 0.2, 0.8, 10, 0.4}, {"b", 0.3, 0.0, 0.9, 3}});
/// std::println("{}", p.subtitle_text()); // interval: bound; highest upper bound b, highest estimate a
/// @endcode
[[nodiscard]] graphics::RPlot plot_arm_estimates(const std::vector<ArmEstimate>& arms, const std::string& title = "Arm estimates",
                                                 const std::string& bound_label = "bound");

} // namespace datamunge::rl
