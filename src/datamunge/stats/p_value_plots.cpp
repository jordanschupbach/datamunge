/// @file p_value_plots.cpp
/// @brief P-value histogram, Benjamini–Hochberg and volcano plots.

#include <datamunge/stats/p_value_plots.hpp>

#include <datamunge/stats/discovery_bounds.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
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

void check_p(const std::vector<double>& p, const char* who) {
  if (p.empty()) throw std::invalid_argument(std::format("{}: no p-values", who));
  for (double v : p)
    if (!(v >= 0 && v <= 1)) throw std::invalid_argument(std::format("{}: p-values must lie in [0, 1]", who));
}

void check_q(double q, const char* who) {
  if (!(q > 0 && q < 1)) throw std::invalid_argument(std::format("{}: q must lie in (0, 1)", who));
}

/// Number of BH rejections and the largest rejected p-value (NaN when none).
std::pair<std::size_t, double> bh(const std::vector<double>& p, double q) {
  std::vector<double> s = p;
  std::ranges::sort(s);
  const double m = static_cast<double>(s.size());
  std::size_t k = 0;
  for (std::size_t i = 0; i < s.size(); ++i)
    if (s[i] <= static_cast<double>(i + 1) * q / m) k = i + 1;
  return {k, k ? s[k - 1] : kNaN};
}

} // namespace

RPlot plot_p_value_histogram(const std::vector<double>& p, std::size_t bins) {
  check_p(p, "plot_p_value_histogram");
  if (bins == 0) throw std::invalid_argument("plot_p_value_histogram: need at least one bin");
  const double n = static_cast<double>(p.size()), w = 1.0 / static_cast<double>(bins);
  std::vector<double> count(bins, 0.0);
  for (double v : p) count[std::min(bins - 1, static_cast<std::size_t>(v / w))] += 1;
  auto plot = RPlot::create();
  double top = 1;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = w * static_cast<double>(b), e = a + w, h = count[b] / (n * w);
    if (h > 0) plot.polygon({a, e, e, a}, {0, 0, h, h}, RGBA{191, 219, 254}, true);
    top = std::max(top, h);
  }
  const double pi0 = storey_qvalues(p).front().null_fraction;
  plot.lines({0, 1}, {pi0, pi0}, std::format("estimated null level π0 = {:.3g}", pi0), kRed, 2.0);
  plot.title("P-value histogram")
      .subtitle(std::format("{} tests; estimated null fraction {:.3g}", p.size(), pi0))
      .x_label("p-value")
      .y_label("Density")
      .x_limits(0, 1)
      .y_limits(0, top * 1.2);
  return plot;
}

RPlot plot_benjamini_hochberg(const std::vector<double>& p, double q) {
  check_p(p, "plot_benjamini_hochberg");
  check_q(q, "plot_benjamini_hochberg");
  std::vector<double> s = p;
  std::ranges::sort(s);
  const auto [k, cut] = bh(p, q);
  const double m = static_cast<double>(s.size());
  const double floor = std::max(1e-300, std::min(s.front() > 0 ? s.front() : 1e-300, q / m) / 10);
  std::vector<double> rx, ry, ax, ay;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const double x = std::log10(static_cast<double>(i + 1)), y = std::log10(std::max(s[i], floor));
    (i < k ? rx : ax).push_back(x), (i < k ? ry : ay).push_back(y);
  }
  auto plot = RPlot::create();
  plot.lines({0, std::log10(m)}, {std::log10(q / m), std::log10(q)}, kInk, 1.4);
  if (!ax.empty()) plot.points(ax, ay, RGBA{100, 116, 139, 0.7}, 3);
  if (!rx.empty()) plot.points(rx, ry, kRed, 3.5);
  const double ylo = std::log10(floor);
  plot.title("Sorted p-values")
      .subtitle(std::format("red: {} of {} rejected at FDR {:g}; line p = iq/m", k, s.size(), q))
      .x_label("log10 rank")
      .y_label("log10 p-value")
      .y_limits(ylo - 0.3, 0.6);
  return plot;
}

RPlot plot_volcano(const std::vector<double>& effect, const std::vector<double>& p, double q, double min_effect) {
  check_p(p, "plot_volcano");
  check_q(q, "plot_volcano");
  if (effect.size() != p.size()) throw std::invalid_argument("plot_volcano: one effect per p-value");
  for (double e : effect)
    if (!std::isfinite(e)) throw std::invalid_argument("plot_volcano: effects must be finite");
  if (!(min_effect >= 0)) throw std::invalid_argument("plot_volcano: min_effect must be nonnegative");
  const auto [k, cut] = bh(p, q);
  double pmin = 1;
  for (double v : p)
    if (v > 0) pmin = std::min(pmin, v);
  const double ytop = -std::log10(pmin) * 1.05 + 0.5;
  std::vector<double> rx, ry, gx, gy;
  std::size_t hits = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const double y = p[i] > 0 ? -std::log10(p[i]) : ytop;
    const bool hit = k && p[i] <= cut && std::abs(effect[i]) >= min_effect;
    hits += hit;
    (hit ? rx : gx).push_back(effect[i]), (hit ? ry : gy).push_back(y);
  }
  auto plot = RPlot::create();
  if (k) plot.abline_h(-std::log10(cut), kInk, 1.0);
  if (min_effect > 0) plot.abline_v(-min_effect, kLight, 1.0).abline_v(min_effect, kLight, 1.0);
  if (!gx.empty()) plot.points(gx, gy, RGBA{100, 116, 139, 0.55}, 2.8);
  if (!rx.empty()) plot.points(rx, ry, kRed, 3.2);
  plot.title("Volcano plot")
      .subtitle(std::format("{} of {} discoveries at FDR {:g}{}", hits, p.size(), q,
                            min_effect > 0 ? std::format(" with |effect| ≥ {:g}", min_effect) : ""))
      .x_label("Effect")
      .y_label("−log10 p-value")
      .y_limits(0, ytop * 1.08);
  return plot;
}

RLayout plot_p_values(const std::vector<double>& p, const std::vector<double>& effect, double q, double min_effect) {
  auto layout = RLayout::create(1, effect.empty() ? 2 : 3);
  layout.add(plot_p_value_histogram(p)).add(plot_benjamini_hochberg(p, q));
  if (!effect.empty()) layout.add(plot_volcano(effect, p, q, min_effect));
  layout.size(effect.empty() ? 1000 : 1400, 440).fit_panels();
  return layout;
}

} // namespace datamunge::stats
