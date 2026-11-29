/// @file group_sequential_plots.cpp
/// @brief Boundary and spending plots.

#include <datamunge/stats/group_sequential_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RLayout plot_group_sequential(const FutilityDesign& design, const std::vector<double>& observed_z) {
  const auto& t = design.fractions;
  const std::size_t k = t.size();
  if (observed_z.size() > k) throw std::invalid_argument("plot_group_sequential: more statistics than looks");
  for (double z : observed_z)
    if (std::isnan(z)) throw std::invalid_argument("plot_group_sequential: NaN statistic");
  double lo = *std::ranges::min_element(design.futility), hi = *std::ranges::max_element(design.efficacy);
  for (double z : observed_z) lo = std::min(lo, z), hi = std::max(hi, z);
  lo = std::min(lo, 0.0) - 0.6, hi += 0.6;
  auto b = RPlot::create();
  // Stop regions as polygons over the step boundaries between looks.
  std::vector<double> ux{t.front()}, uy{hi}, lx{t.front()}, ly{lo};
  for (std::size_t i = 0; i < k; ++i) ux.push_back(t[i]), uy.push_back(design.efficacy[i]);
  ux.push_back(t.back()), uy.push_back(hi);
  for (std::size_t i = 0; i < k; ++i) lx.push_back(t[i]), ly.push_back(design.futility[i]);
  lx.push_back(t.back()), ly.push_back(lo);
  b.polygon(ux, uy, RGBA{220, 38, 38, 0.12}, true).polygon(lx, ly, RGBA{37, 99, 235, 0.12}, true);
  b.abline_h(0, kLight, 1.0);
  b.lines(t, design.efficacy, "efficacy (reject)", kRed, 2.2).points(t, design.efficacy, kRed, 4.5);
  b.lines(t, design.futility, "futility (accept)", kBlue, 2.2).points(t, design.futility, kBlue, 4.5);
  std::string decision = observed_z.empty() ? "no data yet" : "continue";
  if (!observed_z.empty()) {
    // The trial ends at the first efficacy crossing; later statistics are not drawn.
    std::size_t shown = observed_z.size();
    for (std::size_t i = 0; i < observed_z.size(); ++i)
      if (observed_z[i] >= design.efficacy[i]) {
        shown = i + 1;
        break;
      }
    std::vector<double> ox(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(shown));
    std::vector<double> oz(observed_z.begin(), observed_z.begin() + static_cast<std::ptrdiff_t>(shown));
    b.lines(ox, oz, "observed Z", kInk, 1.8).points(ox, oz, kInk, 5.5);
    for (std::size_t i = 0; i < observed_z.size(); ++i) {
      if (observed_z[i] >= design.efficacy[i]) {
        decision = std::format("look {}: Z = {:.3g} ≥ {:.3g}, stop for efficacy", i + 1, observed_z[i], design.efficacy[i]);
        break;
      }
      if (observed_z[i] < design.futility[i]) {
        decision = std::format("look {}: Z = {:.3g} < {:.3g}, futility (non-binding)", i + 1, observed_z[i], design.futility[i]);
        break;
      }
      decision = std::format("look {}: Z = {:.3g} between boundaries, continue", i + 1, observed_z[i]);
    }
  }
  b.title("Group-sequential boundaries")
      .subtitle(decision)
      .x_label("Information fraction")
      .y_label("Z statistic")
      .x_limits(0, 1.02)
      .y_limits(lo, hi + 0.15 * (hi - lo));
  // Spending functions as proportions of their totals.
  auto s = RPlot::create();
  std::vector<double> g = linspace(0, 1, 101), ya, yb;
  for (double u : g) {
    ya.push_back(alpha_spent(u, design.alpha_spending) / design.alpha_spending.alpha);
    yb.push_back(alpha_spent(u, design.beta_spending) / design.beta_spending.alpha);
  }
  s.lines(g, ya, std::format("α spent (total {:g})", design.alpha_spending.alpha), kRed, 2.0)
      .lines(g, yb, std::format("β spent (total {:g})", design.beta_spending.alpha), kBlue, 2.0);
  std::vector<double> pa, pb;
  for (std::size_t i = 0; i < k; ++i) {
    pa.push_back(design.cumulative_alpha[i] / design.alpha_spending.alpha);
    pb.push_back(alpha_spent(t[i], design.beta_spending) / design.beta_spending.alpha);
  }
  s.points(t, pa, kRed, 4.5).points(t, pb, kBlue, 4.5);
  s.title("Error spending")
      .subtitle(std::format("maximum information {:.3f} × fixed design", design.inflation))
      .x_label("Information fraction")
      .y_label("Proportion of total spent")
      .x_limits(0, 1)
      .y_limits(0, 1.3);
  auto layout = RLayout::create(1, 2);
  layout.add(b).add(s).size(1200, 460).fit_panels();
  return layout;
}

} // namespace datamunge::stats
