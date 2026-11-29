/// @file heterogeneity_plots.cpp
/// @brief Sorted CATE and subgroup forest plots.

#include <datamunge/causal/heterogeneity_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <format>
#include <numeric>
#include <stdexcept>
#include <string>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

RLayout plot_heterogeneous_effects(const LinearCate& cate, const std::vector<SubgroupEffect>& subgroups, double ate,
                                   const std::vector<double>& truth) {
  const std::size_t n = cate.cate.size();
  if (n == 0 || cate.cate_lower.size() != n || cate.cate_upper.size() != n)
    throw std::invalid_argument("plot_heterogeneous_effects: need per-unit effects and limits");
  if (!truth.empty() && truth.size() != n) throw std::invalid_argument("plot_heterogeneous_effects: one true effect per unit");
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return cate.cate[a] < cate.cate[b]; });
  std::vector<double> r(n), est(n), lo(n), hi(n), tr;
  std::size_t above = 0, below = 0;
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t i = order[k];
    r[k] = static_cast<double>(k + 1), est[k] = cate.cate[i], lo[k] = cate.cate_lower[i], hi[k] = cate.cate_upper[i];
    above += lo[k] > 0, below += hi[k] < 0;
    if (!truth.empty()) tr.push_back(truth[i]);
  }
  auto left = RPlot::create();
  left.ribbon(r, lo, hi, RGBA{37, 99, 235, 0.18}).abline_h(0, kInk, 1.0);
  // Dashed ATE reference drawn as short segments.
  {
    std::vector<double> x0, x1, y;
    const double step = static_cast<double>(n) / 40.0;
    for (double x = 1; x < static_cast<double>(n); x += 2 * step) x0.push_back(x), x1.push_back(std::min(x + step, static_cast<double>(n))), y.push_back(ate);
    left.segments(x0, y, x1, y, kGrey, 1.2);
  }
  if (!tr.empty()) left.points(r, tr, "true effect", RGBA{220, 38, 38, 0.5}, 2.5);
  left.lines(r, est, "fitted CATE", kBlue, 2.2);
  double ylo = std::min({0.0, *std::ranges::min_element(lo)}), yhi = std::max({0.0, *std::ranges::max_element(hi)});
  for (double t : tr) ylo = std::min(ylo, t), yhi = std::max(yhi, t);
  left.title("Conditional effects, sorted")
      .subtitle(std::format("interval above 0: {} of {}; below 0: {}; dashed: ATE {:.3g}", above, n, below, ate))
      .x_label("Unit rank by fitted effect")
      .y_label("Treatment effect")
      .x_limits(1, static_cast<double>(n))
      .y_limits(ylo - 0.05 * (yhi - ylo), yhi + 0.25 * (yhi - ylo));
  auto layout = RLayout::create(1, subgroups.empty() ? 1 : 2);
  layout.add(left);
  if (!subgroups.empty()) {
    const std::size_t g = subgroups.size();
    std::vector<double> y(g), e(g), l(g), u(g);
    std::vector<std::string> labels(g);
    for (std::size_t k = 0; k < g; ++k) {
      const auto& s = subgroups[k];
      y[k] = static_cast<double>(g - 1 - k), e[k] = s.estimate, l[k] = s.lower, u[k] = s.upper;
      labels[g - 1 - k] = std::format("{} (n = {})", s.group, s.size);
    }
    auto right = RPlot::create();
    right.abline_v(0, kInk, 1.0).abline_v(ate, kGrey, 1.2);
    right.segments(l, y, u, y, kBlue, 2.2).points(e, y, kInk, 6);
    right.y_tick_labels(labels);
    double xlo = std::min({0.0, ate, *std::ranges::min_element(l)}), xhi = std::max({0.0, ate, *std::ranges::max_element(u)});
    right.title("Subgroup effects")
        .subtitle("estimates with confidence intervals; grey line: ATE")
        .x_label("Average treatment effect in subgroup")
        .y_label("")
        .x_limits(xlo - 0.08 * (xhi - xlo), xhi + 0.08 * (xhi - xlo))
        .y_limits(-0.6, static_cast<double>(g) - 0.4);
    layout.add(right);
  }
  layout.size(subgroups.empty() ? 640 : 1200, 440).fit_panels();
  return layout;
}

} // namespace datamunge::causal
