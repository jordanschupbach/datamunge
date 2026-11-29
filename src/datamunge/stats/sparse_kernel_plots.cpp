/// @file sparse_kernel_plots.cpp
/// @brief Sparse kernel regression plots.

#include <datamunge/stats/sparse_kernel_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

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

RLayout plot_relevance_fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& grid,
                           const std::vector<double>& mean, const std::vector<double>& sd, const std::vector<char>& retained,
                           const RelevanceFitOptions& o) {
  const std::size_t n = x.size(), m = grid.size();
  if (n == 0 || y.size() != n || retained.size() != n) throw std::invalid_argument("plot_relevance_fit: x, y and retained must match");
  if (m < 2 || mean.size() != m || sd.size() != m) throw std::invalid_argument("plot_relevance_fit: mean and sd must match the grid");
  if (!o.truth.empty() && o.truth.size() != m) throw std::invalid_argument("plot_relevance_fit: truth must match the grid");
  if (!o.weights.empty() && o.weights.size() != n) throw std::invalid_argument("plot_relevance_fit: one weight per training point");
  for (std::size_t i = 1; i < m; ++i)
    if (!(grid[i] > grid[i - 1])) throw std::invalid_argument("plot_relevance_fit: grid must increase");
  for (double s : sd)
    if (!(s >= 0)) throw std::invalid_argument("plot_relevance_fit: sd must be non-negative");
  std::vector<double> lo(m), hi(m);
  for (std::size_t i = 0; i < m; ++i) lo[i] = mean[i] - o.z * sd[i], hi[i] = mean[i] + o.z * sd[i];
  auto top = RPlot::create();
  top.ribbon(grid, lo, hi, RGBA{37, 99, 235, 0.18});
  if (!o.truth.empty()) top.lines(grid, o.truth, "truth", RGBA{22, 163, 74}, 1.6);
  top.lines(grid, mean, "predictive mean", RGBA{37, 99, 235}, 2.2);
  top.points(x, y, "data", RGBA{75, 85, 99, 0.75}, 3.2);
  std::vector<double> rx, ry, rw;
  std::size_t outside = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (retained[i]) rx.push_back(x[i]), ry.push_back(y[i]), rw.push_back(o.weights.empty() ? 0.0 : o.weights[i]);
    // Band at x[i] by linear interpolation on the grid (clamped at the ends).
    const auto it = std::ranges::upper_bound(grid, x[i]);
    double l, h;
    if (it == grid.begin()) l = lo.front(), h = hi.front();
    else if (it == grid.end()) l = lo.back(), h = hi.back();
    else {
      const std::size_t k = static_cast<std::size_t>(it - grid.begin());
      const double t = (x[i] - grid[k - 1]) / (grid[k] - grid[k - 1]);
      l = lo[k - 1] + t * (lo[k] - lo[k - 1]), h = hi[k - 1] + t * (hi[k] - hi[k - 1]);
    }
    outside += y[i] < l || y[i] > h;
  }
  if (!rx.empty()) top.points(rx, ry, o.point_name, RGBA{220, 38, 38}, 7.0).points(rx, ry, RGBA{255, 255, 255}, 4.2).points(rx, ry, RGBA{75, 85, 99}, 3.2);
  // Shared x limits so the weight stems line up with the fit above.
  const double pad = 0.03 * (grid.back() - grid.front());
  const double xl = std::min(grid.front(), *std::ranges::min_element(x)) - pad, xr = std::max(grid.back(), *std::ranges::max_element(x)) + pad;
  top.x_limits(xl, xr);
  top.title("Sparse kernel fit")
      .subtitle(std::format("{} of {} points retained; {} outside the ±{} sd band", rx.size(), n, outside, graphics::format_value(o.z, 3)))
      .x_label(o.x_label).y_label(o.y_label);
  if (o.weights.empty()) {
    auto layout = RLayout::create(1, 1);
    layout.add(top).size(950, 520).fit_panels();
    return layout;
  }
  auto bottom = RPlot::create();
  if (!rx.empty()) bottom.stems(rx, rw, 0.0, RGBA{220, 38, 38}, 2.0).points(rx, rw, RGBA{220, 38, 38}, 5.0);
  bottom.abline_h(0.0, kGrey, 1.0).x_limits(xl, xr)
      .title("Weights of the retained basis functions").x_label(o.x_label).y_label("weight");
  auto layout = RLayout::create(2, 1);
  layout.add(top).add(bottom).size(950, 820).fit_panels();
  return layout;
}

} // namespace datamunge::stats
