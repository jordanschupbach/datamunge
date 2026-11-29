/// @file training_plots.cpp
/// @brief Training and validation curves with the selected epoch.

#include <datamunge/stats/training_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

namespace {
std::vector<double> labels_for(std::size_t n, const std::vector<double>& epochs) {
  if (!epochs.empty()) {
    if (epochs.size() != n) throw std::invalid_argument("training history: one epoch label per value");
    return epochs;
  }
  std::vector<double> e(n);
  for (std::size_t i = 0; i < n; ++i) e[i] = static_cast<double>(i + 1);
  return e;
}
std::string fv(double v) { return graphics::format_value(v, 4); }
} // namespace

BestEpoch best_epoch(const MetricHistory& m, const std::vector<double>& epochs) {
  if (m.validation.empty()) throw std::invalid_argument("best_epoch: no validation series");
  const auto e = labels_for(m.validation.size(), epochs);
  std::size_t best = m.validation.size();
  for (std::size_t i = 0; i < m.validation.size(); ++i) {
    const double v = m.validation[i];
    if (std::isnan(v)) continue;
    if (best == m.validation.size() || (m.higher_is_better ? v > m.validation[best] : v < m.validation[best])) best = i;
  }
  if (best == m.validation.size()) throw std::invalid_argument("best_epoch: every validation value is NaN");
  return {best, e[best], m.validation[best]};
}

graphics::RLayout plot_training_history(const std::vector<MetricHistory>& metrics, const std::vector<double>& epochs, std::size_t select_by) {
  if (metrics.empty()) throw std::invalid_argument("plot_training_history: no metrics");
  if (select_by >= metrics.size()) throw std::invalid_argument("plot_training_history: select_by out of range");
  std::size_t n = 0;
  for (const auto& m : metrics)
    for (const auto* s : {&m.train, &m.validation})
      if (!s->empty()) {
        if (n && s->size() != n) throw std::invalid_argument("plot_training_history: series differ in length");
        n = s->size();
      }
  const auto e = labels_for(n, epochs);
  const auto sel = best_epoch(metrics[select_by], e);
  auto layout = graphics::RLayout::create(1, metrics.size());
  for (std::size_t q = 0; q < metrics.size(); ++q) {
    const auto& m = metrics[q];
    auto p = graphics::RPlot::create();
    double lo = 1e300, hi = -1e300;
    for (const auto* s : {&m.train, &m.validation})
      for (double v : *s)
        if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    if (lo > hi) lo = 0, hi = 1;
    const double span = hi - lo > 0 ? hi - lo : 1.0;
    p.lines({sel.epoch, sel.epoch}, {lo - 0.05 * span, hi + 0.05 * span}, graphics::RGBA{148, 163, 184}, 1.2);
    if (!m.train.empty()) p.lines(e, m.train, "training", graphics::RGBA{37, 99, 235}, 2.0);
    if (!m.validation.empty()) p.lines(e, m.validation, "validation", graphics::RGBA{220, 38, 38}, 2.0);
    std::vector<double> mx, my;
    for (const auto* s : {&m.train, &m.validation})
      if (!s->empty() && std::isfinite((*s)[sel.index])) mx.push_back(sel.epoch), my.push_back((*s)[sel.index]);
    if (!mx.empty()) p.points(mx, my, std::format("selected epoch {}", fv(sel.epoch)), graphics::RGBA{22, 163, 74}, 6.0);
    std::string sub = std::format("selected epoch {}:", fv(sel.epoch));
    if (!m.train.empty()) sub += std::format(" train {}", fv(m.train[sel.index]));
    if (!m.validation.empty()) {
      sub += std::format("{} validation {}", m.train.empty() ? "" : ",", fv(m.validation[sel.index]));
      if (q == select_by) {
        sub += std::format("; final validation {}", fv(m.validation.back()));
      } else {
        const auto b = best_epoch(m, e);
        sub += std::format("; best validation {} at epoch {}", fv(b.value), fv(b.epoch));
      }
    }
    p.y_limits(lo - 0.05 * span, hi + 0.4 * span).title(m.name).subtitle(sub).x_label("epoch").y_label(m.name);
    layout.add(p);
  }
  return layout;
}

graphics::RPlot plot_lr_schedules(const std::vector<NamedSchedule>& schedules) {
  if (schedules.empty() || schedules.front().rates.empty()) throw std::invalid_argument("plot_lr_schedules: need nonempty schedules");
  const std::size_t n = schedules.front().rates.size();
  const auto pal = graphics::class_palette();
  std::vector<double> t(n);
  for (std::size_t i = 0; i < n; ++i) t[i] = static_cast<double>(i);
  auto p = graphics::RPlot::create();
  std::string sub = std::format("summed rate over {} updates:", n);
  double hi = 0;
  for (std::size_t q = 0; q < schedules.size(); ++q) {
    const auto& s = schedules[q];
    if (s.rates.size() != n) throw std::invalid_argument("plot_lr_schedules: schedules differ in length");
    double sum = 0;
    for (double r : s.rates) sum += r, hi = std::max(hi, r);
    p.lines(t, s.rates, s.name, pal[q % pal.size()], 2.0);
    sub += std::format("{} {} {}", q ? ";" : "", s.name, graphics::format_value(sum, 4));
  }
  p.y_limits(0.0, 1.5 * (hi > 0 ? hi : 1.0)).title("Learning-rate schedules").subtitle(sub).x_label("update").y_label("learning rate");
  return p;
}

LrRangeTest lr_range_test(const std::vector<double>& lr, const std::vector<double>& loss, double beta, double skip_start) {
  const std::size_t n = lr.size();
  if (n < 3 || loss.size() != n) throw std::invalid_argument("lr_range_test: need at least three paired points");
  if (!(beta >= 0 && beta < 1)) throw std::invalid_argument("lr_range_test: beta must be in [0, 1)");
  if (!(skip_start >= 0 && skip_start < 1)) throw std::invalid_argument("lr_range_test: skip_start must be in [0, 1)");
  for (std::size_t i = 0; i < n; ++i) {
    if (!(lr[i] > 0) || !std::isfinite(loss[i]) || (i && !(lr[i] > lr[i - 1]))) throw std::invalid_argument("lr_range_test: rates must be positive and increasing, losses finite");
  }
  LrRangeTest r;
  double avg = 0, pw = 1;
  for (std::size_t i = 0; i < n; ++i) {
    avg = beta * avg + (1 - beta) * loss[i], pw *= beta;
    r.smoothed.push_back(avg / (1 - pw));
  }
  r.minimum = static_cast<std::size_t>(std::ranges::min_element(r.smoothed) - r.smoothed.begin());
  double best = 1e300;
  const auto first = std::min(r.minimum, static_cast<std::size_t>(std::floor(skip_start * static_cast<double>(n))));
  r.steepest = first;
  for (std::size_t i = first; i <= r.minimum; ++i) {
    const std::size_t a = i ? i - 1 : 0, b = std::min(i + 1, n - 1);
    const double slope = (r.smoothed[b] - r.smoothed[a]) / (std::log10(lr[b]) - std::log10(lr[a]));
    if (slope < best) best = slope, r.steepest = i;
  }
  r.steepest_lr = lr[r.steepest], r.minimum_lr = lr[r.minimum];
  return r;
}

graphics::RPlot plot_lr_range_test(const std::vector<double>& lr, const std::vector<double>& loss, double beta, double skip_start) {
  const auto r = lr_range_test(lr, loss, beta, skip_start);
  std::vector<double> x;
  for (double v : lr) x.push_back(std::log10(v));
  const auto ticks = graphics::log10_ticks(lr.front(), lr.back());
  // Keep the view on the useful range: divergent losses would flatten everything else.
  const double first = r.smoothed.front(), floor_v = r.smoothed[r.minimum];
  const double cap = first + 1.5 * (first - floor_v + 1e-12);
  std::vector<double> raw(loss);
  std::size_t clipped = 0;
  for (double& v : raw) clipped += v > cap, v = std::min(v, cap);
  std::vector<double> sm(r.smoothed);
  for (double& v : sm) v = std::min(v, cap);
  auto p = graphics::RPlot::create();
  p.lines(x, raw, "loss", graphics::RGBA{148, 163, 184, 0.7}, 1.0)
      .lines(x, sm, "smoothed loss", graphics::RGBA{37, 99, 235}, 2.2)
      .points({x[r.steepest]}, {sm[r.steepest]}, "steepest descent", graphics::RGBA{22, 163, 74}, 7.0)
      .points({x[r.minimum]}, {sm[r.minimum]}, "minimum", graphics::RGBA{220, 38, 38}, 7.0);
  double lo = 1e300;
  for (double v : raw) lo = std::min(lo, v);
  p.y_limits(lo - 0.05 * (cap - lo), cap + 0.35 * (cap - lo));
  p.x_ticks(ticks.positions, ticks.labels)
      .title("Learning-rate range test")
      .subtitle(std::format("steepest descent at lr {:.3g}; minimum smoothed loss {} at lr {:.3g}", r.steepest_lr,
                            graphics::format_value(r.smoothed[r.minimum], 4), r.minimum_lr) +
                (clipped ? std::format("; {} losses above {} drawn at the top", clipped, graphics::format_value(cap, 3)) : std::string()))
      .x_label("learning rate (log scale)").y_label("loss");
  return p;
}

} // namespace datamunge::stats
