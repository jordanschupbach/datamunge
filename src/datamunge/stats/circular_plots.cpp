/// @file circular_plots.cpp
/// @brief Rose diagram and circular density displays: wrappers over circular_plots.h.

#include <datamunge/stats/circular_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/circular_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

double circular_kde_concentration(const std::vector<double>& angles) {
  double out = 0;
  base::check(datamunge_stats_circular_kde_concentration(angles.data(), angles.size(), &out));
  return out;
}

std::vector<double> circular_kde(const std::vector<double>& angles, const std::vector<double>& at, double concentration) {
  std::vector<double> out(at.size());
  base::check(datamunge_stats_circular_kde(angles.data(), angles.size(), at.data(), at.size(), concentration, out.data()));
  return out;
}

RLayout plot_circular(const std::vector<double>& angles, const CircularPlotOptions& options) {
  const datamunge_stats_CircularPlotOptions o{options.bins, options.kernel_concentration, options.confidence,
                                              options.compass, options.von_mises};
  RPlot rose = RPlot::create(), dp = RPlot::create();
  graphics::detail::Builder br(rose), bd(dp);
  datamunge_plot_PlotBuilder* const panels[2] = {br.c(), bd.c()};
  base::check(datamunge_stats_plot_circular(panels, angles.data(), angles.size(), &o));
  auto layout = RLayout::create(1, 2);
  layout.add(rose).add(dp);
  return layout;
}

} // namespace datamunge::stats
