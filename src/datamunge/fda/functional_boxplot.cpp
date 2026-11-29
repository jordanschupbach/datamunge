/// @file functional_boxplot.cpp
/// @brief Modified band depth and functional boxplots.

#include <datamunge/fda/functional_boxplot.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::fda {

std::vector<double> modified_band_depth(const linalg::DenseMatrix<double>& X) {
  const std::size_t n = X.rows(), m = X.cols();
  if (n < 2 || m == 0) throw std::invalid_argument("modified_band_depth: need at least two curves and one grid point");
  std::vector<double> acc(n, 0.0), col(n), rank(n);
  std::vector<std::size_t> idx(n);
  const double nd = static_cast<double>(n);
  for (std::size_t t = 0; t < m; ++t) {
    for (std::size_t i = 0; i < n; ++i) col[i] = X(i, t);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::ranges::stable_sort(idx, [&](auto a, auto b) { return col[a] < col[b]; });
    for (std::size_t i = 0; i < n;) {
      std::size_t j = i;
      while (j + 1 < n && col[idx[j + 1]] == col[idx[i]]) ++j;
      for (std::size_t q = i; q <= j; ++q) rank[idx[q]] = 0.5 * static_cast<double>(i + j) + 1.0;
      i = j + 1;
    }
    for (std::size_t i = 0; i < n; ++i) acc[i] += (rank[i] - 1.0) * (nd - rank[i]);
  }
  std::vector<double> depth(n);
  const double pairs = nd * (nd - 1.0) / 2.0;
  for (std::size_t i = 0; i < n; ++i) depth[i] = (acc[i] / static_cast<double>(m) + nd - 1.0) / pairs;
  return depth;
}

FunctionalBoxplot functional_boxplot(const linalg::DenseMatrix<double>& X, double factor, double fraction) {
  if (!(factor >= 0)) throw std::invalid_argument("functional_boxplot: factor must be nonnegative");
  if (!(fraction > 0 && fraction <= 1)) throw std::invalid_argument("functional_boxplot: central_fraction must be in (0, 1]");
  const std::size_t n = X.rows(), m = X.cols();
  FunctionalBoxplot b;
  b.depth = modified_band_depth(X);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::stable_sort(order, [&](auto a, auto c) { return b.depth[a] > b.depth[c]; });
  b.median = order.front();
  const std::size_t keep = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(n))));
  b.central.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep));
  std::ranges::sort(b.central);
  b.central_lower.assign(m, 1e300), b.central_upper.assign(m, -1e300);
  for (auto i : b.central)
    for (std::size_t t = 0; t < m; ++t) b.central_lower[t] = std::min(b.central_lower[t], X(i, t)), b.central_upper[t] = std::max(b.central_upper[t], X(i, t));
  b.fence_lower.resize(m), b.fence_upper.resize(m);
  for (std::size_t t = 0; t < m; ++t) {
    const double r = b.central_upper[t] - b.central_lower[t];
    b.fence_lower[t] = b.central_lower[t] - factor * r, b.fence_upper[t] = b.central_upper[t] + factor * r;
  }
  b.whisker_lower.assign(m, 1e300), b.whisker_upper.assign(m, -1e300);
  for (std::size_t i = 0; i < n; ++i) {
    bool out = false;
    for (std::size_t t = 0; t < m && !out; ++t) out = X(i, t) < b.fence_lower[t] || X(i, t) > b.fence_upper[t];
    if (out) {
      b.outliers.push_back(i);
      continue;
    }
    for (std::size_t t = 0; t < m; ++t) b.whisker_lower[t] = std::min(b.whisker_lower[t], X(i, t)), b.whisker_upper[t] = std::max(b.whisker_upper[t], X(i, t));
  }
  return b;
}

graphics::RPlot plot_functional_boxplot(const std::vector<double>& grid, const linalg::DenseMatrix<double>& X, double factor) {
  if (grid.size() != X.cols()) throw std::invalid_argument("plot_functional_boxplot: one grid point per column");
  const auto b = functional_boxplot(X, factor);
  const std::size_t n = X.rows(), m = X.cols();
  const auto row = [&](std::size_t i) {
    std::vector<double> y(m);
    for (std::size_t t = 0; t < m; ++t) y[t] = X(i, t);
    return y;
  };
  auto plot = graphics::RPlot::create();
  for (std::size_t i = 0; i < n; ++i)
    if (!std::ranges::binary_search(b.outliers, i)) plot.lines(grid, row(i), graphics::RGBA{148, 163, 184, 0.45}, 0.8);
  std::vector<double> px(grid), py(b.central_upper);
  px.insert(px.end(), grid.rbegin(), grid.rend());
  py.insert(py.end(), b.central_lower.rbegin(), b.central_lower.rend());
  plot.polygon(px, py, graphics::RGBA{147, 51, 234, 0.25}, true)
      .lines(grid, b.central_upper, "central 50% region", graphics::RGBA{126, 34, 206}, 1.4)
      .lines(grid, b.central_lower, graphics::RGBA{126, 34, 206}, 1.4)
      .lines(grid, b.whisker_upper, "whiskers", graphics::RGBA{37, 99, 235}, 1.6)
      .lines(grid, b.whisker_lower, graphics::RGBA{37, 99, 235}, 1.6)
      .lines(grid, row(b.median), "median (deepest) curve", graphics::RGBA{17, 24, 39}, 2.6);
  std::string list;
  for (std::size_t q = 0; q < b.outliers.size(); ++q) {
    const auto i = b.outliers[q];
    const auto y = row(i);
    plot.lines(grid, y, q == 0 ? "outliers" : "", graphics::RGBA{220, 38, 38}, 1.8);
    // Label at the grid point where the curve is furthest outside its fence.
    std::size_t at = 0;
    double worst = -1e300;
    for (std::size_t t = 0; t < m; ++t) {
      const double e = std::max(b.fence_lower[t] - y[t], y[t] - b.fence_upper[t]);
      if (e > worst) worst = e, at = t;
    }
    plot.text(grid[at], y[at], std::format(" {}", i + 1), graphics::RGBA{153, 27, 27}, 12.0, 0.0);
    list += (q ? ", " : "") + std::to_string(i + 1);
  }
  double lo = 1e300, hi = -1e300;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t t = 0; t < m; ++t) lo = std::min(lo, X(i, t)), hi = std::max(hi, X(i, t));
  plot.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.35 * (hi - lo + 1e-12));
  plot.title("Functional boxplot")
      .subtitle(std::format("{} curves; median curve {}; {} outlier(s){}{}", n, b.median + 1, b.outliers.size(), b.outliers.empty() ? "" : ": ", list))
      .x_label("t").y_label("curve value");
  return plot;
}

} // namespace datamunge::fda
