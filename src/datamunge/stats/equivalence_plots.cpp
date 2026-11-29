/// @file equivalence_plots.cpp
/// @brief Equivalence interval plot.

#include <datamunge/stats/equivalence_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_equivalence(const std::vector<EquivalenceInterval>& intervals, double lower_margin, double upper_margin,
                       bool ratio_scale, const std::string& x_label) {
  if (intervals.empty()) throw std::invalid_argument("plot_equivalence: no intervals");
  if (!(upper_margin > lower_margin)) throw std::invalid_argument("plot_equivalence: margins must increase");
  const auto f = [&](double v) { return ratio_scale ? std::exp(v) : v; };
  const double ml = f(lower_margin), mu = f(upper_margin), ref = f(0);
  double lo = ml, hi = mu;
  for (const auto& r : intervals) {
    if (!(r.lower <= r.upper)) throw std::invalid_argument("plot_equivalence: interval limits reversed");
    lo = std::min(lo, f(r.lower)), hi = std::max(hi, f(r.upper));
  }
  const double pad = 0.08 * (hi - lo);
  const std::size_t n = intervals.size();
  auto p = RPlot::create();
  const double top = static_cast<double>(n) - 0.4, bottom = -0.6;
  p.polygon({ml, mu, mu, ml}, {bottom, bottom, top, top}, RGBA{37, 99, 235, 0.10}, true);
  p.segments({ml, mu}, {bottom, bottom}, {ml, mu}, {top, top}, kBlue, 1.4);
  p.segments({ref}, {bottom}, {ref}, {top}, kInk, 1.0);
  std::vector<std::string> labels(n);
  std::size_t eq = 0, inc = 0, neq = 0;
  for (std::size_t k = 0; k < n; ++k) {
    const auto& r = intervals[k];
    const double y = static_cast<double>(n - 1 - k), a = f(r.lower), b = f(r.upper);
    RGBA c = kGrey;
    if (r.lower > lower_margin && r.upper < upper_margin) c = kBlue, ++eq;
    else if (r.upper < lower_margin || r.lower > upper_margin) c = kRed, ++neq;
    else ++inc;
    p.segments({a, a, b}, {y, y - 0.12, y - 0.12}, {b, a, b}, {y, y + 0.12, y + 0.12}, c, 2.5);
    p.points({f(r.estimate)}, {y}, c, 5);
    labels[n - 1 - k] = r.label;
  }
  std::size_t longest = 0;
  for (const auto& l : labels) longest = std::max(longest, l.size());
  p.y_tick_labels(labels)
      .margins(std::max(90.0, 7.0 * static_cast<double>(longest) + 30.0), 24, 72, 72)
      .title("Equivalence")
      .subtitle(std::format("{} equivalent, {} inconclusive, {} not equivalent", eq, inc, neq))
      .x_label(!x_label.empty() ? x_label : ratio_scale ? "Ratio" : "Difference")
      .y_label("")
      .x_limits(lo - pad, hi + pad)
      .y_limits(bottom, top + 0.3);
  return p;
}

RPlot plot_equivalence(const TostResult& result, const TostOptions& options, bool ratio_scale) {
  return plot_equivalence({{"estimate", result.estimate, result.conf_low, result.conf_high}}, options.lower_margin,
                          options.upper_margin, ratio_scale);
}

} // namespace datamunge::stats
