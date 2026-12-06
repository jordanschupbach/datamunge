/// @file trace_panels.cpp
/// @brief C++ layout adapter for native iteration trace panels.
#include <datamunge/plot/trace_panels.hpp>
#include <datamunge/plot/trace_panels.h>

#include "detail/builder.hpp"

#include <optional>
#include <utility>

namespace datamunge::graphics {
namespace {

/// @brief Keeps one plot and builder alive while the C trace routine creates its layers.
struct Panels {
  RLayout layout; ///< C++ container for completed panels.
  std::optional<RPlot> plot; ///< Current panel, retained while builder borrows it.
  std::optional<detail::Builder> builder; ///< Native builder for the current panel.

  /// @brief Creates the next empty panel and lends its builder to the C routine.
  static datamunge_status acquire(void* context, std::size_t, datamunge_plot_PlotBuilder* out) noexcept {
    auto& self = *static_cast<Panels*>(context);
    return base::guard([&] {
      self.builder.reset();
      self.plot.emplace(RPlot::create());
      self.builder.emplace(*self.plot);
      *out = *self.builder->c();
    });
  }

  /// @brief Copies the finished panel into its row-major place while catching C++ exceptions.
  static datamunge_status complete(void* context, std::size_t, datamunge_plot_PlotBuilder*) noexcept {
    auto& self = *static_cast<Panels*>(context);
    return base::guard([&] { self.layout.add(*self.plot); });
  }
};

} // namespace

RLayout trace_panels(const std::vector<double>& x, const std::vector<TracePanel>& panels, const std::string& x_label) {
  const std::size_t count = panels.size();
  const bool valid_count = count >= 1 && count <= 4;
  std::vector<std::vector<datamunge_plot_TraceSeriesView>> series(valid_count ? count : 0);
  std::vector<datamunge_plot_TracePanelView> views;
  views.reserve(series.size());
  for (std::size_t i = 0; i < series.size(); ++i) {
    const auto& panel = panels[i];
    series[i].reserve(panel.series.size());
    for (const auto& [name, values] : panel.series)
      series[i].push_back({base::text(name), values.data(), values.size()});
    views.push_back({base::text(panel.title), base::text(panel.y_label), series[i].data(), series[i].size()});
  }
  Panels output{RLayout::create(1, valid_count ? count : 1), {}, {}};
  datamunge_plot_SmallMultipleGrid grid{};
  base::check(datamunge_plot_trace_panels(x.data(), x.size(), views.data(), count, base::text(x_label),
      &Panels::acquire, &Panels::complete, &output, &grid));
  output.layout.size(grid.width, grid.height);
  return std::move(output.layout);
}

} // namespace datamunge::graphics
