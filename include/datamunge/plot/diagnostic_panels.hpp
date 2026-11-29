#pragma once
/// @file diagnostic_panels.hpp
/// @brief Lays out a model family's standard figures as one panel, the shape behind every
///        `plot_diagnostics()` method.
#include <datamunge/plot/plot.hpp>

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Arranges plots in a grid: one row for up to three, 2 × 2 for four, two rows of three
///        for five or six, then rows of three.
/// @param panels The figures, in reading order.
/// @param title Optional layout title.
/// @return The layout, sized about 520 × 430 pixels per panel.
/// @throws std::invalid_argument If @p panels is empty.
/// @par Example
/// @code
/// auto a = dm::graphics::RPlot::create();
/// a.line({0, 1}, {0, 1});
/// const auto l = dm::graphics::diagnostic_panels({a, a, a, a});
/// std::println("{}", l.panel_count()); // 4
/// @endcode
/// @see optional_panel()
inline RLayout diagnostic_panels(const std::vector<RPlot>& panels, const std::string& title = "") {
  if (panels.empty()) throw std::invalid_argument("diagnostic_panels: no panels");
  const std::size_t n = panels.size(), cols = n == 4 ? 2 : std::min<std::size_t>(n, 3), rows = (n + cols - 1) / cols;
  auto l = RLayout::create(rows, cols);
  for (const auto& p : panels) l.add(p);
  if (!title.empty()) l.title(title);
  l.size(static_cast<int>(520 * cols), static_cast<int>(430 * rows + (title.empty() ? 0 : 40))).fit_panels();
  return l;
}

/// @brief Appends a figure to @p panels when it exists for this fit: a plot method that throws
///        std::invalid_argument (for example a cross-validation curve of a fit that did not
///        cross-validate) is skipped.
/// @param panels The list to extend.
/// @param make Builds the figure.
/// @par Example
/// @code
/// std::vector<dm::graphics::RPlot> v;
/// dm::graphics::optional_panel(v, [] { return dm::graphics::RPlot::create(); });
/// dm::graphics::optional_panel(v, []() -> dm::graphics::RPlot { throw std::invalid_argument("none"); });
/// std::println("{}", v.size()); // 1
/// @endcode
/// @see diagnostic_panels()
inline void optional_panel(std::vector<RPlot>& panels, const std::function<RPlot()>& make) {
  try {
    panels.push_back(make());
  } catch (const std::invalid_argument&) {
  }
}

}  // namespace datamunge::graphics
