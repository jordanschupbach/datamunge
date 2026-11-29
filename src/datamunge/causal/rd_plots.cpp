/// @file rd_plots.cpp
/// @brief Regression-discontinuity and running-variable density figures.

#include <datamunge/causal/rd_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

/// @brief Helpers private to this file.
namespace {

/// @brief Kernel weight at scaled distance u from the cutoff.
double kernel(RdKernel k, double u) {
  const double a = std::abs(u);
  if (a > 1) return 0.0;
  switch (k) {
    case RdKernel::triangular: return 1 - a;
    case RdKernel::epanechnikov: return 0.75 * (1 - u * u);
    case RdKernel::uniform: return 0.5;
  }
  return 0.0;
}

/// Kernel-weighted polynomial fit of order p in u = x - c; returns coefficients.
std::vector<double> local_poly(const std::vector<double>& u, const std::vector<double>& y, RdKernel k, double h, int p) {
  const auto m = static_cast<std::size_t>(p + 1);
  std::vector<std::vector<double>> a(m, std::vector<double>(m + 1, 0.0));
  for (std::size_t i = 0; i < u.size(); ++i) {
    const double w = kernel(k, u[i] / h);
    if (w <= 0) continue;
    std::vector<double> pw(m, 1.0);
    for (std::size_t r = 1; r < m; ++r) pw[r] = pw[r - 1] * u[i];
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c < m; ++c) a[r][c] += w * pw[r] * pw[c];
      a[r][m] += w * pw[r] * y[i];
    }
  }
  for (std::size_t c = 0; c < m; ++c) {
    std::size_t piv = c;
    for (std::size_t r = c + 1; r < m; ++r)
      if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
    std::swap(a[c], a[piv]);
    if (std::abs(a[c][c]) < 1e-300) throw std::runtime_error("plot_rd: singular local fit");
    for (std::size_t r = 0; r < m; ++r)
      if (r != c) {
        const double f = a[r][c] / a[c][c];
        for (std::size_t j = c; j <= m; ++j) a[r][j] -= f * a[c][j];
      }
  }
  std::vector<double> beta(m);
  for (std::size_t r = 0; r < m; ++r) beta[r] = a[r][m] / a[r][r];
  return beta;
}

/// @brief Evaluates the polynomial with coefficients b (constant first) at u.
double eval_poly(const std::vector<double>& b, double u) {
  double v = 0;
  for (std::size_t r = b.size(); r-- > 0;) v = v * u + b[r];
  return v;
}

} // namespace

RLayout plot_rd(const std::vector<double>& outcome, const std::vector<double>& running, const RdOptions& options,
                std::size_t bins, const std::vector<double>& scales) {
  if (bins == 0) throw std::invalid_argument("plot_rd: need at least one bin per side");
  for (double s : scales)
    if (!(s > 0)) throw std::invalid_argument("plot_rd: bandwidth scales must be positive");
  const auto fit = regression_discontinuity(outcome, running, options);
  const double c = options.cutoff;
  const auto [lo_it, hi_it] = std::ranges::minmax_element(running);
  const double lo = *lo_it, hi = *hi_it;
  // Binned means.
  std::vector<double> bx, by;
  for (int side = 0; side < 2; ++side) {
    const double a = side ? c : lo, b = side ? hi : c;
    const double width = (b - a) / static_cast<double>(bins);
    std::vector<double> sum(bins, 0.0), cnt(bins, 0.0);
    for (std::size_t i = 0; i < running.size(); ++i) {
      const bool right = running[i] >= c;
      if (right != (side == 1)) continue;
      const auto k = std::min(bins - 1, static_cast<std::size_t>(std::max(0.0, (running[i] - a) / width)));
      sum[k] += outcome[i], cnt[k] += 1;
    }
    for (std::size_t k = 0; k < bins; ++k)
      if (cnt[k] > 0) bx.push_back(a + (static_cast<double>(k) + 0.5) * width), by.push_back(sum[k] / cnt[k]);
  }
  auto main = RPlot::create();
  main.abline_v(c, kLight, 1.0);
  main.points(bx, by, "binned means", kGrey, 4.5);
  for (int side = 0; side < 2; ++side) {
    const double h = side ? fit.h_right : fit.h_left;
    std::vector<double> u, y;
    for (std::size_t i = 0; i < running.size(); ++i)
      if ((running[i] >= c) == (side == 1)) u.push_back(running[i] - c), y.push_back(outcome[i]);
    const auto beta = local_poly(u, y, options.kernel, h, options.order);
    const double from = side ? 0.0 : -std::min(h, c - lo), to = side ? std::min(h, hi - c) : 0.0;
    const auto grid = linspace(from, to, 60);
    std::vector<double> gx, gy;
    for (double g : grid) gx.push_back(c + g), gy.push_back(eval_poly(beta, g));
    main.lines(gx, gy, side ? "" : "local polynomial fit", kBlue, 2.2);
  }
  main.segments({c}, {fit.left_limit}, {c}, {fit.right_limit}, kRed, 3.0);
  main.title("Regression discontinuity")
      .subtitle(std::format("jump {:.3g}; robust 95% CI [{:.3g}, {:.3g}]; h = {:.3g}", fit.conventional.estimate,
                            fit.robust.lower, fit.robust.upper, fit.h_left))
      .x_label("Running variable")
      .y_label("Outcome");
  {
    double ylo = *std::ranges::min_element(by), yhi = *std::ranges::max_element(by);
    ylo = std::min({ylo, fit.left_limit, fit.right_limit}), yhi = std::max({yhi, fit.left_limit, fit.right_limit});
    main.y_limits(ylo - 0.05 * (yhi - ylo), yhi + 0.25 * (yhi - ylo));
  }
  auto layout = RLayout::create(1, scales.empty() ? 1 : 2);
  layout.add(main);
  if (!scales.empty()) {
    std::vector<double> sx, est, l, u;
    for (double s : scales) {
      auto o = options;
      o.bandwidth = s * fit.h_left;
      o.bias_bandwidth = std::max(fit.b_left, o.bandwidth);
      const auto r = regression_discontinuity(outcome, running, o);
      sx.push_back(o.bandwidth), est.push_back(r.conventional.estimate);
      l.push_back(r.robust.lower), u.push_back(r.robust.upper);
    }
    auto sens = RPlot::create();
    sens.abline_h(0, kLight, 1.0).abline_v(fit.h_left, kLight, 1.0);
    sens.segments(sx, l, sx, u, kBlue, 2.0).points(sx, est, kInk, 5);
    const double ylo = std::min(0.0, *std::ranges::min_element(l)), yhi = std::max(0.0, *std::ranges::max_element(u));
    sens.title("Estimate against bandwidth")
        .subtitle("conventional estimate, robust 95% CI; grey: selected h")
        .x_label("Bandwidth h")
        .y_label("Jump at the cutoff")
        .y_limits(ylo - 0.08 * (yhi - ylo), yhi + 0.12 * (yhi - ylo));
    layout.add(sens);
  }
  layout.size(scales.empty() ? 640 : 1200, 440).fit_panels();
  return layout;
}

RPlot plot_rd_density(const RdDensityTest& test, double cutoff) {
  if (test.bin_centers.empty() || test.bin_heights.size() != test.bin_centers.size())
    throw std::invalid_argument("plot_rd_density: the test has no bins");
  auto p = RPlot::create();
  const double b = test.bin_width, h = test.bandwidth;
  double top = 0;
  for (std::size_t k = 0; k < test.bin_centers.size(); ++k) {
    const double a = test.bin_centers[k] - b / 2, e = test.bin_centers[k] + b / 2, v = test.bin_heights[k];
    if (v > 0) p.polygon({a, e, e, a}, {0, 0, v, v}, RGBA{191, 219, 254}, true);
    top = std::max(top, v);
  }
  for (int side = 0; side < 2; ++side) {
    std::vector<double> u, y;
    for (std::size_t k = 0; k < test.bin_centers.size(); ++k)
      if ((test.bin_centers[k] >= cutoff) == (side == 1)) u.push_back(test.bin_centers[k] - cutoff), y.push_back(test.bin_heights[k]);
    if (u.size() < 2) continue;
    const auto beta = local_poly(u, y, RdKernel::triangular, h, 1);
    std::vector<double> gx, gy;
    for (double g : linspace(side ? 0.0 : -h, side ? h : 0.0, 40)) gx.push_back(cutoff + g), gy.push_back(eval_poly(beta, g));
    p.lines(gx, gy, kBlue, 2.2);
  }
  p.abline_v(cutoff, kLight, 1.0);
  p.segments({cutoff}, {test.density_left}, {cutoff}, {test.density_right}, kRed, 3.0);
  p.title("Running-variable density")
      .subtitle(std::format("log jump {:.3f} (SE {:.3f}), z = {:.2f}, p = {:.3f}; h = {:.3g}", test.log_difference,
                            test.standard_error, test.z, test.p_value, h))
      .x_label("Running variable")
      .y_label("Density")
      .y_limits(0, top * 1.2);
  return p;
}

} // namespace datamunge::causal
