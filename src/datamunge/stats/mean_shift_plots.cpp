/// @file mean_shift_plots.cpp
/// @brief Gaussian mean-shift paths, basins and density surface.

#include <datamunge/stats/mean_shift_plots.hpp>

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/mean_shift.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

std::vector<std::vector<double>> mean_shift_path(const linalg::DenseMatrix<double>& X, const std::vector<double>& start, double h,
                                                 std::size_t max_iterations, double tolerance) {
  if (!(h > 0)) throw std::invalid_argument("mean_shift_path: bandwidth must be positive");
  if (X.rows() == 0 || start.size() != X.cols()) throw std::invalid_argument("mean_shift_path: start must have one value per column");
  const std::size_t n = X.rows(), d = X.cols();
  std::vector<std::vector<double>> path{start};
  std::vector<double> cur = start, next(d), logw(n);
  for (std::size_t it = 0; it < max_iterations; ++it) {
    double top = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      double s = 0;
      for (std::size_t j = 0; j < d; ++j) s += (X(i, j) - cur[j]) * (X(i, j) - cur[j]);
      logw[i] = -0.5 * s / (h * h), top = std::max(top, logw[i]);
    }
    double total = 0;
    std::ranges::fill(next, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      const double w = std::exp(logw[i] - top);
      total += w;
      for (std::size_t j = 0; j < d; ++j) next[j] += w * X(i, j);
    }
    double step = 0;
    for (std::size_t j = 0; j < d; ++j) next[j] /= total, step += (next[j] - cur[j]) * (next[j] - cur[j]);
    cur = next, path.push_back(cur);
    if (std::sqrt(step) <= tolerance * h) break;
  }
  return path;
}

graphics::RPlot plot_mean_shift(const linalg::DenseMatrix<double>& X, double h, const MeanShiftPlotOptions& o) {
  if (X.cols() != 2) throw std::invalid_argument("plot_mean_shift: data must have two columns");
  const auto fit = fit_mean_shift(X, h, {.max_iterations = o.max_iterations});
  const std::size_t n = X.rows(), K = fit.modes.rows();
  double x0 = X(0, 0), x1 = X(0, 0), y0 = X(0, 1), y1 = X(0, 1);
  for (std::size_t i = 0; i < n; ++i) x0 = std::min(x0, X(i, 0)), x1 = std::max(x1, X(i, 0)), y0 = std::min(y0, X(i, 1)), y1 = std::max(y1, X(i, 1));
  x0 -= h, x1 += h, y0 -= h, y1 += h;
  const auto nearest_mode = [&](const std::vector<double>& p) {
    std::size_t best = 0;
    double bd = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      const double dd = std::hypot(fit.modes(k, 0) - p[0], fit.modes(k, 1) - p[1]);
      if (dd < bd) bd = dd, best = k;
    }
    return best;
  };
  const auto pal = graphics::class_palette();
  std::vector<graphics::RGB> fills;
  for (std::size_t k = 0; k < K; ++k) {
    const auto t = graphics::tint(pal[k % pal.size()], 0.85);
    fills.push_back({static_cast<unsigned char>(t.r), static_cast<unsigned char>(t.g), static_cast<unsigned char>(t.b)});
  }
  auto plot = graphics::RPlot::create();
  graphics::add_class_regions(plot, [&](double a, double b) { return nearest_mode(mean_shift_path(X, {a, b}, h, o.max_iterations).back()); },
                              {x0, x1, y0, y1}, std::max<std::size_t>(o.resolution, 2), fills);
  // Kernel density on the grid (unnormalised: contour levels are relative).
  const std::size_t g = std::max<std::size_t>(o.resolution, 2) + 1;
  std::vector<double> gx(g), gy(g);
  for (std::size_t i = 0; i < g; ++i) gx[i] = x0 + (x1 - x0) * static_cast<double>(i) / static_cast<double>(g - 1), gy[i] = y0 + (y1 - y0) * static_cast<double>(i) / static_cast<double>(g - 1);
  std::vector<std::vector<double>> z(g, std::vector<double>(g, 0.0));  // z[y][x]
  double zmax = 0;
  for (std::size_t r = 0; r < g; ++r)
    for (std::size_t c = 0; c < g; ++c) {
      double s = 0;
      for (std::size_t i = 0; i < n; ++i) s += std::exp(-0.5 * (std::pow(X(i, 0) - gx[c], 2) + std::pow(X(i, 1) - gy[r], 2)) / (h * h));
      z[r][c] = s, zmax = std::max(zmax, s);
    }
  for (std::size_t l = 1; l <= o.contour_levels; ++l)
    plot.contour(gx, gy, z, zmax * static_cast<double>(l) / static_cast<double>(o.contour_levels + 1), graphics::RGBA{71, 85, 105, 0.7}, 0.9);
  std::size_t longest = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto path = mean_shift_path(X, {X(i, 0), X(i, 1)}, h, o.max_iterations);
    longest = std::max(longest, path.size() - 1);
    std::vector<double> px, py;
    for (const auto& p : path) px.push_back(p[0]), py.push_back(p[1]);
    plot.lines(px, py, graphics::RGBA{30, 41, 59, 0.35}, 0.8);
  }
  std::vector<std::size_t> held(K, 0);
  for (auto l : fit.labels) ++held[l];
  std::string sizes;
  for (std::size_t k = 0; k < K; ++k) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < n; ++i)
      if (fit.labels[i] == k) px.push_back(X(i, 0)), py.push_back(X(i, 1));
    plot.points(px, py, std::format("mode {} basin ({})", k + 1, held[k]), pal[k % pal.size()], 3.5);
    sizes += (sizes.empty() ? "" : ", ") + std::to_string(held[k]);
  }
  std::vector<double> mx, my;
  for (std::size_t k = 0; k < K; ++k) mx.push_back(fit.modes(k, 0)), my.push_back(fit.modes(k, 1));
  plot.points(mx, my, "modes", graphics::RGBA{17, 24, 39}, 9.0);
  plot.x_limits(x0, x1).y_limits(y0, y1).title("Mean shift")
      .subtitle(std::format("bandwidth {}: {} mode{} holding {} observations; paths take up to {} steps", graphics::format_value(h, 3), K, K == 1 ? "" : "s",
                            sizes, longest))
      .x_label(o.x_label).y_label(o.y_label);
  return plot;
}

} // namespace datamunge::stats
