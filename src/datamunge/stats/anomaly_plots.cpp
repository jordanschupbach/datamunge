/// @file anomaly_plots.cpp
/// @brief Anomaly scores over the data and their distribution (wrapper over anomaly_plots.h).

#include <datamunge/stats/anomaly_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/anomaly_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RLayout plot_anomaly_scores(const std::vector<double>& s, double thr, const AnomalyPlotOptions& o) {
  datamunge_stats_AnomalyPlotOptions c = datamunge_stats_AnomalyPlotOptions_default();
  c.labels = o.labels.data();
  c.n_labels = o.labels.size();
  c.x = o.x.data();
  c.n_x = o.x.size();
  c.x_label = base::text(o.x_label);
  c.score_label = base::text(o.score_label);
  c.bins = o.bins;
  c.title = base::text(o.title);
  auto left = graphics::RPlot::create();
  auto right = graphics::RPlot::create();
  {
    graphics::detail::Builder bl(left), br(right);
    base::check(datamunge_stats_plot_anomaly_scores(bl.c(), br.c(), s.data(), s.size(), thr, &c));
  }
  return graphics::RLayout::create(1, 2).add(left).add(right);
}

} // namespace datamunge::stats
