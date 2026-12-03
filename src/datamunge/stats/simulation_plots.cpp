/// @file simulation_plots.cpp
/// @brief Monte Carlo summary plots (wrapper over simulation_plots.h).

#include <datamunge/stats/simulation_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/simulation_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {
std::vector<datamunge_stats_SimulationSeries> views(const std::vector<SimulationSeries>& series) {
  std::vector<datamunge_stats_SimulationSeries> out;
  out.reserve(series.size());
  for (const auto& s : series) out.push_back({base::text(s.name), s.values.data(), s.values.size()});
  return out;
}
}  // namespace

RunningMean running_mean(const std::vector<double>& v) {
  RunningMean r;
  r.n.resize(v.size()), r.mean.resize(v.size()), r.se.resize(v.size());
  base::check(datamunge_stats_running_mean(v.data(), v.size(), r.n.data(), r.mean.data(), r.se.data()));
  return r;
}

graphics::RPlot plot_running_mean(const std::vector<SimulationSeries>& series, const RunningMeanPlotOptions& o) {
  const auto s = views(series);
  const datamunge_stats_RunningMeanPlotOptions c{o.truth.has_value(), o.truth.value_or(0.0), o.z, o.burn_in, o.log_x,
                                                 base::text(o.value_label), base::text(o.title)};
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_running_mean(b.c(), s.data(), s.size(), &c));
  return p;
}

graphics::RPlot plot_replicates(const std::vector<SimulationSeries>& series, const ReplicatePlotOptions& o) {
  const auto s = views(series);
  const datamunge_stats_ReplicatePlotOptions c{o.truth.has_value(), o.truth.value_or(0.0), o.bins, o.normal_fit,
                                               base::text(o.value_label), base::text(o.title)};
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_replicates(b.c(), s.data(), s.size(), &c));
  return p;
}

}  // namespace datamunge::stats
