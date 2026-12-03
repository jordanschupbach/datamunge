/// @file conformal_plots.cpp
/// @brief Conformal interval and prediction-set diagnostics (wrappers over conformal_plots.h).

#include <datamunge/stats/conformal_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/conformal_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_conformal_intervals(const std::vector<double>& x, const std::vector<double>& truth, const std::vector<double>& lower,
                                 const std::vector<double>& upper, const ConformalIntervalPlotOptions& o) {
  const datamunge_stats_ConformalIntervalPlotOptions co{o.alpha, o.bins, o.max_points, base::text(o.x_label),
                                                        base::text(o.y_label), base::text(o.title)};
  auto band = RPlot::create();
  auto cond = RPlot::create();
  {
    graphics::detail::Builder b1(band), b2(cond);
    base::check(datamunge_stats_plot_conformal_intervals(b1.c(), b2.c(), x.data(), x.size(), truth.data(), truth.size(),
                                                         lower.data(), lower.size(), upper.data(), upper.size(), &co));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(band).add(cond);
  return layout;
}

RLayout plot_conformal_sets(const std::vector<SplitConformalClassifier::Evaluation>& ev, const std::vector<std::string>& methods,
                            const std::vector<std::string>& classes, double alpha) {
  std::vector<datamunge_stats_ConformalEvaluationView> views;
  views.reserve(ev.size());
  for (const auto& e : ev)
    views.push_back({e.coverage, e.average_set_size, e.empty_rate, e.class_coverage.data(), e.class_coverage.size(),
                     e.size_counts.data(), e.size_counts.size()});
  const graphics::detail::TextArray m(methods), c(classes);
  auto sizes = RPlot::create();
  auto cc = RPlot::create();
  {
    graphics::detail::Builder b1(sizes), b2(cc);
    base::check(datamunge_stats_plot_conformal_sets(b1.c(), b2.c(), views.data(), views.size(), m.data(), m.size(),
                                                    c.data(), c.size(), alpha));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(sizes).add(cc);
  return layout;
}

} // namespace datamunge::stats
