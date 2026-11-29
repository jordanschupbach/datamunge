/// @file test_reference_plots.cpp
/// @brief Null distribution, rejection region and observed statistic.

#include <datamunge/stats/test_reference_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

std::string num(double v) { return std::format("{:.3g}", v); }

} // namespace

RPlot test_reference_plot(const NullReference& reference, double statistic, Alternative alternative, double alpha,
                          const std::string& statistic_name) {
  if (!std::isfinite(statistic)) throw std::invalid_argument("test_reference_plot: statistic must be finite");
  const auto [lo, hi] = reference_critical_values(reference, alpha, alternative);
  const double p = reference_p_value(reference, statistic, alternative);
  auto plot = RPlot::create();
  const RGBA reject{220, 38, 38, 0.55};
  std::string region;
  if (std::isfinite(lo) && std::isfinite(hi)) region = "≤ " + num(lo) + " or ≥ " + num(hi);
  else if (std::isfinite(lo)) region = "≤ " + num(lo);
  else if (std::isfinite(hi)) region = "≥ " + num(hi);
  std::string sub = region.empty()
                        ? std::format("observed {}, p = {:.3g}; no outcome is significant at {:g}%", num(statistic), p, 100 * alpha)
                        : std::format("observed {}, p = {:.3g}; reject at {:g}% if {}", num(statistic), p, 100 * alpha, region);
  double top = 0;
  if (reference.family == NullReference::Family::discrete) {
    std::vector<double> x0, y0, x1, y1, rx0, ry0, rx1, ry1;
    double size = 0;
    for (std::size_t k = 0; k < reference.support.size(); ++k) {
      const double s = reference.support[k], m = reference.mass[k];
      const bool in = s <= lo || s >= hi;
      (in ? rx0 : x0).push_back(s), (in ? ry0 : y0).push_back(0), (in ? rx1 : x1).push_back(s), (in ? ry1 : y1).push_back(m);
      if (in) size += m;
      top = std::max(top, m);
    }
    if (!x0.empty()) plot.segments(x0, y0, x1, y1, kBlue, 3.0);
    if (!rx0.empty()) plot.segments(rx0, ry0, rx1, ry1, kRed, 3.0);
    if (!region.empty()) sub += std::format("; size {:.3g}", size);
    const double a = reference.support.front(), b = reference.support.back(), pad = 0.04 * (b - a) + 0.5;
    plot.x_limits(std::min(a, statistic) - pad, std::max(b, statistic) + pad);
  } else {
    const bool positive = reference.family == NullReference::Family::chi_squared || reference.family == NullReference::Family::f;
    double a = positive ? 0.0 : reference_critical_values(reference, 0.001, Alternative::TwoSided).first;
    double b = reference_critical_values(reference, positive ? 0.001 : 0.001, positive ? Alternative::Greater : Alternative::TwoSided).second;
    if (!positive) a = std::min(a, -std::abs(statistic) * 1.1), b = std::max(b, std::abs(statistic) * 1.1);
    else b = std::max(b, statistic * 1.1);
    // Positive laws start just above 0, where some densities are evaluated as 0 or infinity.
    const auto grid = linspace(positive ? 1e-4 * b : a, b, 400);
    std::vector<double> y;
    for (double x : grid) y.push_back(reference.density(x));
    // Chi-square and F with first df below 2 have an infinite density at 0: scale the axis to
    // the density away from 0 and clip the spike.
    const bool spike = positive && reference.df1 < 2;
    for (std::size_t k = spike ? grid.size() / 50 : 0; k < grid.size(); ++k)
      if (std::isfinite(y[k])) top = std::max(top, y[k]);
    for (double& v : y) v = std::isfinite(v) ? std::min(v, top * 1.15) : top * 1.15;
    const auto shade = [&](double from, double to) {
      if (!(to > from)) return;
      std::vector<double> xs{from}, ys{0};
      for (double x : linspace(from, to, 120)) xs.push_back(x), ys.push_back(std::min(reference.density(x), top));
      xs.push_back(to), ys.push_back(0);
      plot.polygon(xs, ys, reject, true);
    };
    if (std::isfinite(lo)) shade(a, lo);
    if (std::isfinite(hi)) shade(hi, b);
    plot.lines(grid, y, kBlue, 2.2);
    plot.x_limits(a, b);
  }
  plot.abline_v(statistic, kInk, 2.0);
  plot.title("Null distribution and rejection region")
      .subtitle(sub)
      .x_label(statistic_name)
      .y_label(reference.family == NullReference::Family::discrete ? "Null probability" : "Null density")
      .y_limits(0, top * 1.2);
  return plot;
}

} // namespace datamunge::stats
