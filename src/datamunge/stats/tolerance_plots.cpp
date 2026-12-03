/// @file tolerance_plots.cpp
/// @brief Statistical intervals plot (wrapper over tolerance_plots.h).

#include <datamunge/stats/tolerance_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tolerance_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot plot_statistical_intervals(const std::vector<double>& x, const IntervalPlotOptions& o) {
  const datamunge_stats_IntervalPlotOptions co{o.coverage,   o.confidence, o.true_mean,
                                               o.true_lower, o.true_upper, base::text(o.x_label)};
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_statistical_intervals(b.c(), x.data(), x.size(), &co));
  return p;
}

} // namespace datamunge::stats
