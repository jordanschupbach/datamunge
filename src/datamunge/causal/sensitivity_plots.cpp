/// @file sensitivity_plots.cpp
/// @brief Rosenbaum bound and E-value figures.

#include <datamunge/causal/sensitivity_plots.hpp>

#include <datamunge/causal/evalue.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RPlot;
using namespace stats::plot_detail;

RPlot plot_rosenbaum(const std::vector<RosenbaumBound>& bounds, double alpha) {
  if (bounds.size() < 2) throw std::invalid_argument("plot_rosenbaum: need at least two bounds");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_rosenbaum: alpha must lie in (0, 1)");
  std::vector<double> g, up, lo;
  for (std::size_t k = 0; k < bounds.size(); ++k) {
    if (k > 0 && !(bounds[k].gamma > bounds[k - 1].gamma)) throw std::invalid_argument("plot_rosenbaum: gamma must increase");
    g.push_back(bounds[k].gamma), up.push_back(bounds[k].p_upper), lo.push_back(bounds[k].p_lower);
  }
  double crossing = kNaN;
  if (up[0] >= alpha) crossing = g[0];
  else
    for (std::size_t k = 1; k < g.size(); ++k)
      if (up[k] >= alpha) {
        crossing = g[k - 1] + (alpha - up[k - 1]) / (up[k] - up[k - 1]) * (g[k] - g[k - 1]);
        break;
      }
  auto p = RPlot::create();
  std::vector<double> rx = g, ry = lo;
  for (std::size_t k = g.size(); k-- > 0;) rx.push_back(g[k]), ry.push_back(up[k]);
  p.polygon(rx, ry, RGBA{37, 99, 235, 0.15}, true);
  p.lines(g, up, "upper bound", kBlue, 2.2).lines(g, lo, "lower bound", kGrey, 1.6);
  p.abline_h(alpha, kRed, 1.2);
  if (std::isfinite(crossing)) p.abline_v(crossing, kInk, 1.0);
  const std::string sub = std::isfinite(crossing)
                              ? std::format("upper p-value reaches {:g} at Γ ≈ {:.2f}", alpha, crossing)
                              : std::format("upper p-value stays below {:g} up to Γ = {:.3g}", alpha, g.back());
  p.title("Sensitivity to hidden bias")
      .subtitle(sub)
      .x_label("Γ (allowed odds of differential assignment)")
      .y_label("One-sided p-value")
      .y_limits(0, 1.2);
  return p;
}

RPlot plot_evalue(double risk_ratio, double lower, double upper, const std::vector<double>& benchmark_exposure,
                  const std::vector<double>& benchmark_outcome, const std::vector<std::string>& benchmark_names) {
  const auto e = e_value(risk_ratio, lower, upper);
  if (risk_ratio == 1) throw std::invalid_argument("plot_evalue: a risk ratio of 1 needs no confounding");
  if (benchmark_exposure.size() != benchmark_outcome.size() || benchmark_names.size() != benchmark_exposure.size())
    throw std::invalid_argument("plot_evalue: one exposure ratio, outcome ratio and name per benchmark");
  for (std::size_t k = 0; k < benchmark_exposure.size(); ++k)
    if (!(benchmark_exposure[k] >= 1) || !(benchmark_outcome[k] >= 1))
      throw std::invalid_argument("plot_evalue: benchmark ratios must be at least 1");
  const double target = risk_ratio < 1 ? 1 / risk_ratio : risk_ratio;
  double top = e.point * 2.6;
  for (std::size_t k = 0; k < benchmark_exposure.size(); ++k)
    top = std::max({top, benchmark_exposure[k] * 1.15, benchmark_outcome[k] * 1.15});
  auto p = RPlot::create();
  const auto curve = [&](double rr, RGBA c, const std::string& name) {
    // RR_UD = rr (x - 1) / (x - rr) for x > rr, cropped to the plot.
    std::vector<double> x, y;
    const double x0 = rr * (top - 1) / (top - rr);  // where RR_UD reaches the top
    for (double t : linspace(0.0, 1.0, 120)) {
      const double xv = x0 * std::pow(top / x0, t);
      x.push_back(xv), y.push_back(rr * (xv - 1) / (xv - rr));
    }
    p.lines(x, y, name, c, 2.2);
  };
  curve(target, kBlue, std::format("explains away RR = {:.3g}", risk_ratio));
  if (std::isfinite(e.limit) && e.limit > 1) {
    const double lim = risk_ratio >= 1 ? lower : upper;
    curve(lim < 1 ? 1 / lim : lim, kGrey, std::format("explains away limit {:.3g}", lim));
  }
  p.abline(0, 1, kLight, 1.0);
  // Text is centred on its anchor: the estimate's label goes up and right (between its curve and
  // the diagonal), the limit's down and right (below its curve), benchmark labels above.
  const double dx = 0.13 * (top - 1), dy = 0.05 * (top - 1);
  p.points({e.point}, {e.point}, kBlue, 6).text(e.point + dx, e.point + dy, std::format("E = {:.2f}", e.point), kBlue, 12);
  if (std::isfinite(e.limit) && e.limit > 1)
    p.points({e.limit}, {e.limit}, kGrey, 6).text(e.limit + dx, e.limit - 2 * dy, std::format("E = {:.2f}", e.limit), kGrey, 12);
  if (!benchmark_exposure.empty()) {
    p.points(benchmark_exposure, benchmark_outcome, "benchmark", kRed, 6);
    for (std::size_t k = 0; k < benchmark_exposure.size(); ++k)
      p.text(benchmark_exposure[k], benchmark_outcome[k] + dy, benchmark_names[k], kRed, 12);
  }
  p.title("E-value contours")
      .subtitle(std::isfinite(e.limit) ? std::format("E-value {:.3g} for the estimate, {:.3g} for the limit", e.point, e.limit)
                                       : std::format("E-value {:.3g} for the estimate", e.point))
      .x_label("Confounder–exposure risk ratio RR_EU")
      .y_label("Confounder–outcome risk ratio RR_UD")
      .x_limits(1, top)
      .y_limits(1, top * 1.15);
  return p;
}

} // namespace datamunge::causal
