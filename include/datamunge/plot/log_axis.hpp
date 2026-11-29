#pragma once
/// @file log_axis.hpp
/// @brief Decade tick marks for a logarithmic axis. RPlot axes are linear, so a log axis is drawn
///        by plotting log10 of the data and labelling the axis with these ticks.

#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Tick positions (in log10 units) and labels for an axis.
struct AxisTicks {
  std::vector<double> positions;   ///< Positions in plotted (log10) units.
  std::vector<std::string> labels; ///< Labels in data units.
};

/// @brief Decade ticks 10^k covering [@p min_value, @p max_value], placed at k for data plotted as
///        log10(value). Labels are plain decimals for 10^-3 … 10^4 ("0.001", "1", "1000") and
///        "1e-5"-style otherwise. With fewer than two decades in range the ticks also include
///        2 × and 5 × each decade.
/// @param min_value Smallest data value (positive).
/// @param max_value Largest data value (≥ min_value).
/// @return Positions and labels, increasing.
/// @throws std::invalid_argument If a value is not positive and finite or max_value < min_value.
/// @par Example
/// @code
/// const auto t = dm::graphics::log10_ticks(0.002, 30.0);
/// std::println("{} {} {}", t.labels.front(), t.labels.back(), t.positions.back()); // 0.01 10 1
/// @endcode
/// @see RPlot::x_ticks(), RPlot::y_ticks()
[[nodiscard]] AxisTicks log10_ticks(double min_value, double max_value);

} // namespace datamunge::graphics
