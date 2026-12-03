/// @file training_plots.cpp
/// @brief Training and validation curves with the selected epoch (wrapper over training_plots.h).

#include <datamunge/stats/training_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/training_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

namespace {
datamunge_stats_MetricHistory view(const MetricHistory& m) noexcept {
  return {base::text(m.name), m.train.data(), m.train.size(), m.validation.data(), m.validation.size(), m.higher_is_better};
}
} // namespace

BestEpoch best_epoch(const MetricHistory& m, const std::vector<double>& epochs) {
  const auto v = view(m);
  datamunge_stats_BestEpoch b{};
  base::check(datamunge_stats_best_epoch(&v, epochs.data(), epochs.size(), &b));
  return {b.index, b.epoch, b.value};
}

graphics::RLayout plot_training_history(const std::vector<MetricHistory>& metrics, const std::vector<double>& epochs, std::size_t select_by) {
  std::vector<datamunge_stats_MetricHistory> m;
  m.reserve(metrics.size());
  for (const auto& h : metrics) m.push_back(view(h));
  std::vector<graphics::RPlot> plots;
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders;
  std::vector<datamunge_plot_PlotBuilder*> panels;
  plots.reserve(metrics.size());
  builders.reserve(metrics.size());
  panels.reserve(metrics.size());
  for (std::size_t q = 0; q < metrics.size(); ++q) {
    plots.push_back(graphics::RPlot::create());
    builders.push_back(std::make_unique<graphics::detail::Builder>(plots.back()));
    panels.push_back(builders.back()->c());
  }
  base::check(datamunge_stats_plot_training_history(panels.data(), m.data(), m.size(), epochs.data(), epochs.size(), select_by));
  builders.clear();
  auto layout = graphics::RLayout::create(1, metrics.size());
  for (auto& p : plots) layout.add(p);
  return layout;
}

graphics::RPlot plot_lr_schedules(const std::vector<NamedSchedule>& schedules) {
  std::vector<datamunge_stats_NamedSchedule> s;
  s.reserve(schedules.size());
  for (const auto& x : schedules) s.push_back({base::text(x.name), x.rates.data(), x.rates.size()});
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_lr_schedules(b.c(), s.data(), s.size()));
  return p;
}

LrRangeTest lr_range_test(const std::vector<double>& lr, const std::vector<double>& loss, double beta, double skip_start) {
  LrRangeTest r;
  r.smoothed.resize(lr.size());
  datamunge_stats_LrRangeTest c{};
  base::check(datamunge_stats_lr_range_test(lr.data(), lr.size(), loss.data(), loss.size(), beta, skip_start, r.smoothed.data(), &c));
  r.steepest = c.steepest, r.minimum = c.minimum, r.steepest_lr = c.steepest_lr, r.minimum_lr = c.minimum_lr;
  return r;
}

graphics::RPlot plot_lr_range_test(const std::vector<double>& lr, const std::vector<double>& loss, double beta, double skip_start) {
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_lr_range_test(b.c(), lr.data(), lr.size(), loss.data(), loss.size(), beta, skip_start));
  return p;
}

} // namespace datamunge::stats
