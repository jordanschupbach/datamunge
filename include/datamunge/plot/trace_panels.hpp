#pragma once
/// @file trace_panels.hpp
/// @brief Several per-iteration diagnostics of an iterative fit, one panel each, on a shared x axis.

#include <datamunge/plot/plot.hpp>

#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {

/// @brief One panel of trace_panels().
struct TracePanel {
    std::string title;   ///< Panel title.
    std::string y_label; ///< Y-axis label.
    std::vector<std::pair<std::string, std::vector<double>>> series; ///< (legend name, one value per x); an empty name draws no legend entry.
};

/// @brief Draws optimiser or training traces as a row of panels sharing the x values.
///
/// Each panel draws its series as lines in a fixed palette; panels with more than one named
/// series get a legend. Each panel's subtitle gives the first and last value of its first series.
/// @param x Iteration values (e.g. epochs), increasing.
/// @param panels Panels, left to right (1 to 4).
/// @param x_label Shared x-axis label.
/// @return The 1 × k layout.
/// @throws std::invalid_argument For no x, a non-increasing x, 0 or more than 4 panels, an empty panel or a series of the wrong length.
/// @par Example
/// @code
/// const auto l = dm::graphics::trace_panels({0, 1, 2}, {{"loss", "value", {{"", {3, 2, 1.5}}}}});
/// std::println("{}", l.panel(0).subtitle_text()); // 3 → 1.5
/// @endcode
/// @see algorithms::structured_svm_run()
[[nodiscard]] RLayout trace_panels(const std::vector<double>& x, const std::vector<TracePanel>& panels, const std::string& x_label = "iteration");

} // namespace datamunge::graphics
