/// @file conformal_plots.cpp
/// @brief Conformal interval and prediction-set diagnostics.

#include <datamunge/stats/conformal_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

const std::array<RGBA, 6> kMethods{RGBA{37, 99, 235}, RGBA{220, 38, 38}, RGBA{22, 163, 74}, RGBA{217, 119, 6},
                                   RGBA{124, 58, 237}, RGBA{8, 145, 178}};

/// Integer-or-short number for subtitles (1 rather than 1.000).
std::string compact(double v) { return std::format("{:.3g}", v); }

} // namespace

RLayout plot_conformal_intervals(const std::vector<double>& x, const std::vector<double>& truth, const std::vector<double>& lower,
                                 const std::vector<double>& upper, const ConformalIntervalPlotOptions& o) {
  const std::size_t n = x.size();
  if (n == 0 || truth.size() != n || lower.size() != n || upper.size() != n)
    throw std::invalid_argument("plot_conformal_intervals: inputs must be non-empty and of equal length");
  if (!(o.alpha > 0 && o.alpha < 1)) throw std::invalid_argument("plot_conformal_intervals: alpha must lie in (0, 1)");
  if (o.bins == 0) throw std::invalid_argument("plot_conformal_intervals: need at least one bin");
  double cover = 0, width = 0;
  std::vector<char> hit(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i]) || !std::isfinite(truth[i]) || !std::isfinite(lower[i]) || !std::isfinite(upper[i]))
      throw std::invalid_argument("plot_conformal_intervals: values must be finite");
    if (lower[i] > upper[i]) throw std::invalid_argument("plot_conformal_intervals: lower limit above upper limit");
    hit[i] = truth[i] >= lower[i] && truth[i] <= upper[i];
    cover += hit[i], width += upper[i] - lower[i];
  }
  const double nd = static_cast<double>(n);
  cover /= nd, width /= nd;
  // Band panel.
  const std::size_t shown = std::min(n, o.max_points);
  std::vector<std::size_t> order(shown);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
  std::vector<double> bx, by;
  for (std::size_t i : order) bx.push_back(x[i]), by.push_back(lower[i]);
  for (auto it = order.rbegin(); it != order.rend(); ++it) bx.push_back(x[*it]), by.push_back(upper[*it]);
  std::vector<double> cx, cy, mx, my;
  for (std::size_t i = 0; i < shown; ++i) (hit[i] ? cx : mx).push_back(x[i]), (hit[i] ? cy : my).push_back(truth[i]);
  auto band = RPlot::create();
  band.polygon(bx, by, RGBA{191, 219, 254, 0.8}, true);
  if (!cx.empty()) band.points(cx, cy, "covered", RGBA{100, 116, 139, 0.7}, 3);
  if (!mx.empty()) band.points(mx, my, "outside", kRed, 3.5);
  band.title(o.title)
      .subtitle(std::format("coverage {:.1f}% (target {:g}%); mean width {}", 100 * cover, 100 * (1 - o.alpha), compact(width)))
      .x_label(o.x_label)
      .y_label(o.y_label);
  // Conditional coverage.
  const double lo = *std::ranges::min_element(x), hi = *std::ranges::max_element(x);
  const double step = hi > lo ? (hi - lo) / static_cast<double>(o.bins) : 1.0;
  std::vector<double> h(o.bins, 0.0), c(o.bins, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const auto b = std::min(o.bins - 1, static_cast<std::size_t>((x[i] - lo) / step));
    h[b] += hit[i], c[b] += 1;
  }
  std::vector<double> mid, rate, el, eu;
  double rmin = 1, rmax = 0;
  for (std::size_t b = 0; b < o.bins; ++b) {
    if (c[b] == 0) continue;
    const double r = h[b] / c[b], se = std::sqrt(std::max(r * (1 - r), 1e-12) / c[b]);
    mid.push_back(lo + step * (static_cast<double>(b) + 0.5)), rate.push_back(r);
    el.push_back(std::max(0.0, r - 2 * se)), eu.push_back(std::min(1.0, r + 2 * se));
    rmin = std::min(rmin, r), rmax = std::max(rmax, r);
  }
  auto cond = RPlot::create();
  cond.abline_h(1 - o.alpha, kRed, 1.2).segments(mid, el, mid, eu, kBlue, 2.0).lines(mid, rate, kBlue, 1.6).points(mid, rate, kBlue, 6);
  double ylo = 1 - o.alpha;
  for (double v : el) ylo = std::min(ylo, v);
  cond.title("Coverage by bin")
      .subtitle(std::format("{} bins: {:.1f}% to {:.1f}%; bars ±2 SE; red: target", mid.size(), 100 * rmin, 100 * rmax))
      .x_label(o.x_label)
      .y_label("Coverage")
      .x_limits(lo, hi > lo ? hi : lo + 1)
      .y_limits(std::max(0.0, ylo - 0.05), 1.02);
  auto layout = RLayout::create(1, 2);
  layout.add(band).add(cond);
  return layout;
}

RLayout plot_conformal_sets(const std::vector<SplitConformalClassifier::Evaluation>& ev, const std::vector<std::string>& methods,
                            const std::vector<std::string>& classes, double alpha) {
  const std::size_t m = ev.size(), k = classes.size();
  if (m == 0 || methods.size() != m || k == 0) throw std::invalid_argument("plot_conformal_sets: need one name per evaluation and classes");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_conformal_sets: alpha must lie in (0, 1)");
  for (const auto& e : ev)
    if (e.class_coverage.size() != k || e.size_counts.empty() || e.size_counts.size() > k + 1)
      throw std::invalid_argument("plot_conformal_sets: evaluation does not match the classes");
  const double w = 0.8 / static_cast<double>(m);
  // Set sizes.
  auto sizes = RPlot::create();
  std::vector<double> sp;
  std::vector<std::string> sl;
  for (std::size_t s = 0; s <= k; ++s) sp.push_back(static_cast<double>(s)), sl.push_back(std::format("{}", s));
  double top = 0;
  for (std::size_t j = 0; j < m; ++j) {
    const double total = static_cast<double>(std::accumulate(ev[j].size_counts.begin(), ev[j].size_counts.end(), std::size_t{0}));
    for (std::size_t s = 0; s < ev[j].size_counts.size(); ++s) {
      const double f = total > 0 ? static_cast<double>(ev[j].size_counts[s]) / total : 0.0;
      const double x0 = static_cast<double>(s) - 0.4 + w * static_cast<double>(j);
      if (f > 0) sizes.polygon({x0, x0 + 0.92 * w, x0 + 0.92 * w, x0}, {0, 0, f, f}, kMethods[j % kMethods.size()], true);
      top = std::max(top, f);
    }
    sizes.lines({kNaN}, {kNaN}, std::format("{} (mean size {:.2f})", methods[j], ev[j].average_set_size), kMethods[j % kMethods.size()], 6);
  }
  sizes.x_ticks(sp, sl);
  std::string empty;
  for (std::size_t j = 0; j < m; ++j) empty += std::format("{}{} {:.1f}%", j ? ", " : "", methods[j], 100 * ev[j].empty_rate);
  sizes.title("Prediction-set sizes").subtitle("empty sets: " + empty).x_label("Classes in the set").y_label("Share of test points")
      .x_limits(-0.6, static_cast<double>(k) + 0.6).y_limits(0, std::min(1.0, top) * 1.35);
  // Class-conditional coverage.
  auto cc = RPlot::create();
  std::vector<double> cp;
  double cmin = 1, cmax = 0, lowest = 1 - alpha;
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t j = 0; j < m; ++j)
      if (const double v = ev[j].class_coverage[c]; std::isfinite(v)) cmin = std::min(cmin, v), cmax = std::max(cmax, v), lowest = std::min(lowest, v);
  // The axis starts below the lowest coverage, so bars rise from there rather than from 0.
  const double base = std::max(0.0, lowest - 0.15);
  for (std::size_t c = 0; c < k; ++c) {
    for (std::size_t j = 0; j < m; ++j) {
      const double v = ev[j].class_coverage[c];
      if (!std::isfinite(v)) continue;
      const double x0 = static_cast<double>(c) - 0.4 + w * static_cast<double>(j);
      cc.polygon({x0, x0 + 0.92 * w, x0 + 0.92 * w, x0}, {base, base, v, v}, kMethods[j % kMethods.size()], true);
    }
    cp.push_back(static_cast<double>(c));
  }
  for (std::size_t j = 0; j < m; ++j)
    cc.lines({kNaN}, {kNaN}, std::format("{} (overall {:.1f}%)", methods[j], 100 * ev[j].coverage), kMethods[j % kMethods.size()], 6);
  cc.abline_h(1 - alpha, kInk, 1.4);
  cc.x_ticks(cp, classes);
  cc.title("Coverage by true class")
      .subtitle(std::format("class coverage from {:.1f}% to {:.1f}%; target {:g}%", 100 * cmin, 100 * cmax, 100 * (1 - alpha)))
      .x_label("")
      .y_label("Coverage")
      .x_limits(-0.6, static_cast<double>(k) - 0.4)
      .y_limits(base, 1.12);
  auto layout = RLayout::create(1, 2);
  layout.add(sizes).add(cc);
  return layout;
}

} // namespace datamunge::stats
