#pragma once
/// @file membership_plots.hpp
/// @brief Plots of soft (fuzzy or probabilistic) cluster memberships from any method.

#include <datamunge/plot/palette.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Colour of a point with memberships @p u: the membership-weighted mix of the class
///        palette colours (graphics::class_palette()), so a crisp point takes its cluster's colour
///        and an ambiguous point a blend.
/// @param u Memberships, nonnegative, summing to one.
/// @return The mixed colour.
/// @throws std::invalid_argument If @p u is empty, has a negative value, or does not sum to one within 1e-6.
/// @par Example
/// @code
/// const auto c = dm::stats::membership_color({1, 0});
/// std::println("{}", c.r == dm::graphics::class_palette()[0].r); // true
/// @endcode
/// @see plot_membership_points()
[[nodiscard]] graphics::RGBA membership_color(const std::vector<double>& u);

/// @brief Draws two-dimensional points shaded by their memberships (membership_color()), with
///        points whose largest membership is below @p crisp ringed, and optional cluster centres
///        in orange. The y range is extended upward to leave room for the legend.
///
/// The subtitle reads "N points; M with largest membership below T".
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param membership One row of memberships per point.
/// @param centers_x Optional centre x coordinates, one per cluster.
/// @param centers_y Optional centre y coordinates, one per cluster.
/// @param crisp Threshold for ringing a point.
/// @param x_label X-axis label.
/// @param y_label Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, or as membership_color().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_membership_points({0, 1, 2}, {0, 0, 0}, {{1, 0}, {0.5, 0.5}, {0, 1}});
/// std::println("{}", p.subtitle_text()); // 3 points; 1 with largest membership below 0.6
/// @endcode
/// @par References
/// - J. C. Bezdek (1981). Pattern Recognition with Fuzzy Objective Function Algorithms. Plenum.
/// @see membership_color(), plot_membership_bars()
[[nodiscard]] graphics::RPlot plot_membership_points(const std::vector<double>& x, const std::vector<double>& y,
                                                     const std::vector<std::vector<double>>& membership, const std::vector<double>& centers_x = {},
                                                     const std::vector<double>& centers_y = {}, double crisp = 0.6,
                                                     const std::string& x_label = "x1", const std::string& y_label = "x2");

/// @brief Draws one stacked bar of memberships per observation, grouped by hard (largest-membership)
///        cluster and sorted within each group by decreasing largest membership.
///
/// Bars touch, so each cluster's run reads as a band. The subtitle reads "mean largest membership by cluster: a, b, …".
/// @param membership One row per observation.
/// @return The plot.
/// @throws std::invalid_argument If rows differ in length, or as membership_color().
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_membership_bars({{0.9, 0.1}, {0.3, 0.7}, {0.6, 0.4}}).subtitle_text()); // mean largest membership by cluster: 0.75, 0.7
/// @endcode
/// @see plot_membership_points()
[[nodiscard]] graphics::RPlot plot_membership_bars(const std::vector<std::vector<double>>& membership);

} // namespace datamunge::stats
