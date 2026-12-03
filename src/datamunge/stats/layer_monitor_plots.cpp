/// @file layer_monitor_plots.cpp
/// @brief Gradient flow, update ratios and per-layer histograms (wrapper over layer_monitor_plots.h).

#include <datamunge/stats/layer_monitor_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/layer_monitor_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

namespace {
std::vector<datamunge_stats_LayerTrace> traces(const std::vector<LayerTrace>& layers) {
  std::vector<datamunge_stats_LayerTrace> out;
  out.reserve(layers.size());
  for (const auto& l : layers) out.push_back({base::text(l.name), l.values.data(), l.values.size()});
  return out;
}
} // namespace

graphics::RPlot plot_gradient_flow(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, const std::string& title) {
  const auto t = traces(layers);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_gradient_flow(b.c(), steps.data(), steps.size(), t.data(), t.size(), base::text(title)));
  return p;
}

graphics::RPlot plot_update_ratios(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, double reference, const std::string& title) {
  const auto t = traces(layers);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_update_ratios(b.c(), steps.data(), steps.size(), t.data(), t.size(), reference,
                                                 base::text(title)));
  return p;
}

graphics::RLayout plot_layer_histograms(const std::vector<std::string>& names, const std::vector<LayerSnapshot>& snaps, const std::vector<std::size_t>& units,
                                        std::size_t bins, const std::string& value_label) {
  const graphics::detail::TextArray n(names);
  std::vector<std::vector<datamunge_cvec_f64>> views;
  std::vector<datamunge_stats_LayerSnapshot> s;
  views.reserve(snaps.size());
  s.reserve(snaps.size());
  for (const auto& snap : snaps) {
    views.push_back(graphics::detail::rows(snap.layers));
    s.push_back({base::text(snap.label), views.back().data(), views.back().size()});
  }
  std::vector<graphics::RPlot> plots;
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders;
  std::vector<datamunge_plot_PlotBuilder*> panels;
  plots.reserve(names.size());
  builders.reserve(names.size());
  panels.reserve(names.size());
  for (std::size_t l = 0; l < names.size(); ++l) {
    plots.push_back(graphics::RPlot::create());
    builders.push_back(std::make_unique<graphics::detail::Builder>(plots.back()));
    panels.push_back(builders.back()->c());
  }
  base::check(datamunge_stats_plot_layer_histograms(panels.data(), n.data(), n.size(), s.data(), s.size(), units.data(),
                                                    units.size(), bins, base::text(value_label)));
  builders.clear();
  auto layout = graphics::RLayout::create(1, names.size());
  for (auto& p : plots) layout.add(p);
  return layout;
}

} // namespace datamunge::stats
