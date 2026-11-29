/// @file synthetic_control_plots.cpp
/// @brief Synthetic-control paths, gaps, weights and placebos.

#include <datamunge/causal/synthetic_control_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

RLayout plot_synthetic_control(const SyntheticControlData& data, const SyntheticControlPlacebos& result,
                               const std::vector<std::string>& donor_names, const std::vector<double>& periods) {
  const std::size_t T = data.treated_outcome.size(), J = result.treated.weights.size();
  if (result.treated.synthetic.size() != T || result.treated.gap.size() != T)
    throw std::invalid_argument("plot_synthetic_control: result does not match the data");
  if (!donor_names.empty() && donor_names.size() != J)
    throw std::invalid_argument("plot_synthetic_control: one name per donor");
  if (!periods.empty() && periods.size() != T) throw std::invalid_argument("plot_synthetic_control: one period per row");
  std::vector<double> t(T);
  for (std::size_t s = 0; s < T; ++s) t[s] = periods.empty() ? static_cast<double>(s + 1) : periods[s];
  const auto tp = data.treatment_period;
  const double cut = tp == 0 ? t[0] : tp >= T ? t[T - 1] : 0.5 * (t[tp - 1] + t[tp]);
  const auto& f = result.treated;

  auto paths = RPlot::create();
  paths.abline_v(cut, kLight, 1.0)
      .lines(t, f.synthetic, "synthetic", kBlue, 2.2)
      .lines(t, data.treated_outcome, "treated", kRed, 2.2);
  {
    double lo = 1e300, hi = -1e300;
    for (const auto* v : {&f.synthetic, &data.treated_outcome})
      for (double x : *v) lo = std::min(lo, x), hi = std::max(hi, x);
    paths.y_limits(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo));
  }
  paths.title("Treated and synthetic paths").subtitle("vertical line: treatment").x_label("Period").y_label("Outcome");

  auto gap = RPlot::create();
  gap.abline_h(0, kInk, 1.0).abline_v(cut, kLight, 1.0).lines(t, f.gap, kRed, 2.2);
  double post_mean = 0;
  for (std::size_t s = tp; s < T; ++s) post_mean += f.gap[s] / static_cast<double>(T - tp);
  gap.title("Gap: treated − synthetic")
      .subtitle(std::format("RMSPE pre {:.3g}, post {:.3g}; mean post gap {:.3g}", f.pre_rmspe, f.post_rmspe,
                            tp < T ? post_mean : kNaN))
      .x_label("Period")
      .y_label("Gap");

  std::vector<std::size_t> order(J);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return f.weights[a] > f.weights[b]; });
  std::vector<std::string> labels;
  std::vector<double> wx;
  for (std::size_t j : order)
    if (f.weights[j] >= 0.001) {
      labels.push_back(donor_names.empty() ? std::format("donor {}", j + 1) : donor_names[j]);
      wx.push_back(f.weights[j]);
    }
  auto weights = RPlot::create();
  {
    const std::size_t k = wx.size();
    std::vector<std::string> rev(labels.rbegin(), labels.rend());
    std::vector<double> y0(k), y1(k), x0(k, 0.0);
    for (std::size_t i = 0; i < k; ++i) y0[i] = y1[i] = static_cast<double>(k - 1 - i);
    if (k > 0) weights.segments(x0, y0, wx, y1, kBlue, 6.0);
    weights.y_tick_labels(rev);
    weights.title("Donor weights")
        .subtitle(std::format("{} of {} donors with weight ≥ 0.001", k, J))
        .x_label("Weight")
        .y_label("")
        .x_limits(0, std::max(0.05, wx.empty() ? 0.0 : wx.front() * 1.1))
        .y_limits(-0.6, static_cast<double>(k) - 0.4);
  }

  auto plac = RPlot::create();
  plac.abline_h(0, kInk, 1.0).abline_v(cut, kLight, 1.0);
  double lo = 0, hi = 0;
  std::size_t exceed = 0;
  for (std::size_t j : result.included) {
    const auto& g = result.placebos.at(j).gap;
    if (g.size() != T) throw std::invalid_argument("plot_synthetic_control: placebo does not match the data");
    plac.lines(t, g, RGBA{150, 150, 150, 0.55}, 1.0);
    for (double x : g) lo = std::min(lo, x), hi = std::max(hi, x);
    exceed += result.placebos[j].rmspe_ratio >= f.rmspe_ratio;
  }
  plac.lines(t, f.gap, kRed, 2.4);
  for (double x : f.gap) lo = std::min(lo, x), hi = std::max(hi, x);
  plac.title("Placebo gaps")
      .subtitle(std::format("{} of {} placebos have RMSPE ratio ≥ treated; p = {:.3f}", exceed, result.included.size(),
                            result.p_value))
      .x_label("Period")
      .y_label("Gap")
      .y_limits(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo));

  auto layout = RLayout::create(2, 2);
  layout.add(paths).add(gap).add(weights).add(plac).size(1200, 820).fit_panels();
  return layout;
}

} // namespace datamunge::causal
