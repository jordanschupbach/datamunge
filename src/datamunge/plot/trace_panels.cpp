/// @file trace_panels.cpp
/// @brief Multi-panel iteration traces.

#include <datamunge/plot/trace_panels.hpp>
#include <datamunge/plot/palette.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <format>
#include <stdexcept>

namespace datamunge::graphics {

RLayout trace_panels(const std::vector<double>& x, const std::vector<TracePanel>& panels, const std::string& x_label) {
  if (x.empty()) throw std::invalid_argument("trace_panels: no x values");
  for (std::size_t i = 1; i < x.size(); ++i)
    if (!(x[i] > x[i - 1])) throw std::invalid_argument("trace_panels: x must increase");
  if (panels.empty() || panels.size() > 4) throw std::invalid_argument("trace_panels: give 1 to 4 panels");
  const auto& pal = class_palette();
  auto layout = RLayout::create(1, panels.size());
  for (const auto& p : panels) {
    if (p.series.empty()) throw std::invalid_argument("trace_panels: empty panel");
    std::size_t named = 0;
    for (const auto& [name, v] : p.series) {
      if (v.size() != x.size()) throw std::invalid_argument("trace_panels: each series needs one value per x");
      named += !name.empty();
    }
    auto plot = RPlot::create();
    for (std::size_t s = 0; s < p.series.size(); ++s) {
      const auto& [name, v] = p.series[s];
      if (named > 1 && !name.empty()) plot.lines(x, v, name, pal[s % pal.size()], 2.0);
      else plot.lines(x, v, pal[s % pal.size()], 2.0);
    }
    const auto& first = p.series[0].second;
    plot.title(p.title).subtitle(std::format("{} → {}", format_value(first.front(), 4), format_value(first.back(), 4)))
        .x_label(x_label).y_label(p.y_label);
    layout.add(plot);
  }
  layout.size(430 * panels.size(), 440).fit_panels();
  return layout;
}

} // namespace datamunge::graphics
