/// @file capability_plots.cpp
/// @brief Process-capability histogram and index display.

#include <datamunge/stats/capability_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RLayout plot_process_capability(const std::vector<std::vector<double>>& subgroups, const CapabilityOptions& options,
                                const std::string& x_label, double benchmark) {
  const bool has_l = std::isfinite(options.lsl), has_u = std::isfinite(options.usl);
  if (!has_l && !has_u) throw std::invalid_argument("plot_process_capability: need at least one specification limit");
  const auto c = process_capability(subgroups, options);
  std::vector<double> all;
  for (const auto& s : subgroups) all.insert(all.end(), s.begin(), s.end());
  const double dmin = *std::ranges::min_element(all), dmax = *std::ranges::max_element(all);
  double lo = std::min(dmin, c.mean - 4 * c.sigma_overall), hi = std::max(dmax, c.mean + 4 * c.sigma_overall);
  if (has_l) lo = std::min(lo, options.lsl);
  if (has_u) hi = std::max(hi, options.usl);
  const double pad = 0.05 * (hi - lo);
  lo -= pad, hi += pad;
  // Freedman–Diaconis bins over the data range.
  std::vector<double> sorted = all;
  std::ranges::sort(sorted);
  const double n = static_cast<double>(sorted.size());
  const auto q = [&](double p) {
    const double h = (n - 1) * p;
    const auto i = static_cast<std::size_t>(std::floor(h));
    return sorted[i] + (h - static_cast<double>(i)) * (sorted[std::min(sorted.size() - 1, i + 1)] - sorted[i]);
  };
  double width = 2 * (q(0.75) - q(0.25)) / std::cbrt(n);
  if (!(width > 0)) width = (dmax - dmin > 0 ? dmax - dmin : 1.0) / 10;
  const auto bins = static_cast<std::size_t>(std::max(1.0, std::ceil((dmax - dmin) / width)));
  width = (dmax - dmin > 0 ? dmax - dmin : 1.0) / static_cast<double>(bins);
  std::vector<double> count(bins, 0.0);
  for (double v : all) count[std::min(bins - 1, static_cast<std::size_t>((v - dmin) / width))] += 1;
  auto h = RPlot::create();
  double top = 0;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = dmin + width * static_cast<double>(b), e = a + width, d = count[b] / (n * width);
    if (d > 0) h.polygon({a, e, e, a}, {0, 0, d, d}, RGBA{191, 219, 254}, true);
    top = std::max(top, d);
  }
  const auto pdf = [](double x, double m, double s) { return std::exp(-0.5 * (x - m) * (x - m) / (s * s)) / (s * std::sqrt(2 * std::numbers::pi)); };
  const auto grid = linspace(lo, hi, 400);
  std::vector<double> fw, fo;
  for (double x : grid) fw.push_back(pdf(x, c.mean, c.sigma_within)), fo.push_back(pdf(x, c.mean, c.sigma_overall));
  top = std::max({top, *std::ranges::max_element(fw), *std::ranges::max_element(fo)});
  h.lines(grid, fo, "normal, overall SD", kInk, 2.0);
  {
    std::vector<double> x0, y0, x1, y1;
    for (std::size_t k = 0; k + 1 < grid.size(); k += 2) x0.push_back(grid[k]), y0.push_back(fw[k]), x1.push_back(grid[k + 1]), y1.push_back(fw[k + 1]);
    h.segments(x0, y0, x1, y1, kBlue, 2.0);
  }
  const double label_y = 1.12 * top;
  if (has_l) h.abline_v(options.lsl, kRed, 1.8).text(options.lsl, label_y, "LSL", kRed, 12);
  if (has_u) h.abline_v(options.usl, kRed, 1.8).text(options.usl, label_y, "USL", kRed, 12);
  if (std::isfinite(options.target) || (has_l && has_u)) {
    const double t = std::isfinite(options.target) ? options.target : (options.lsl + options.usl) / 2;
    h.abline_v(t, kGrey, 1.0).text(t, label_y, "target", kGrey, 11);
  }
  h.title("Process capability")
      .subtitle(std::format("n = {}; ppm outside: observed {:.3g}, expected {:.3g}; blue dashed: within SD", c.n, c.observed_ppm,
                            c.expected_ppm_overall))
      .x_label(x_label.empty() ? "Measurement" : x_label)
      .y_label("Density")
      .x_limits(lo, hi)
      .y_limits(0, 1.22 * top);
  // Index panel.
  struct Item {
    const char* name;
    const CapabilityIndex* index;
  };
  const Item items[5]{{"Cp", &c.cp}, {"Cpk", &c.cpk}, {"Pp", &c.pp}, {"Ppk", &c.ppk}, {"Cpm", &c.cpm}};
  auto ip = RPlot::create();
  std::vector<double> pos;
  std::vector<std::string> lab;
  double xlo = benchmark, xhi = benchmark;
  std::size_t row = 0;
  for (const auto& it : items) {
    if (!std::isfinite(it.index->value)) continue;
    const double y = -static_cast<double>(row++);
    const bool below = std::isfinite(it.index->lower) && it.index->lower < benchmark;
    const RGBA col = it.index->value < benchmark ? kRed : below ? kGrey : kBlue;
    if (std::isfinite(it.index->lower) && std::isfinite(it.index->upper)) {
      ip.segments({it.index->lower}, {y}, {it.index->upper}, {y}, col, 2.4);
      xlo = std::min(xlo, it.index->lower), xhi = std::max(xhi, it.index->upper);
    }
    ip.points({it.index->value}, {y}, col, 6);
    ip.text(it.index->value, y + 0.28, std::format("{:.2f}", it.index->value), kInk, 11);
    xlo = std::min(xlo, it.index->value), xhi = std::max(xhi, it.index->value);
    pos.insert(pos.begin(), y), lab.insert(lab.begin(), it.name);
  }
  const double ipad = 0.08 * (xhi - xlo + 0.1);
  ip.abline_v(benchmark, kRed, 1.2).abline_v(1.0, kLight, 1.0);
  ip.y_ticks(pos, lab);
  ip.title("Capability indices")
      .subtitle(std::format("{:.0f}% intervals against {:g}: blue above, grey straddling, red below", 100 * options.confidence,
                            benchmark))
      .x_label("Index")
      .y_label("")
      .x_limits(xlo - ipad, xhi + ipad)
      .y_limits(-static_cast<double>(row) + 0.4, 0.7);
  auto layout = RLayout::create(1, 2);
  layout.add(h).add(ip);
  return layout;
}

} // namespace datamunge::stats
