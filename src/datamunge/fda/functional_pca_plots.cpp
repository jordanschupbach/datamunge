/// @file functional_pca_plots.cpp
/// @brief Functional PCA modes, scores and reconstructions.

#include <datamunge/fda/functional_pca_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::fda {

graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const std::vector<double>& mean, const linalg::DenseMatrix<double>& phi,
                                  const std::vector<double>& ev, const std::vector<double>& explained, double mult) {
  const std::size_t m = grid.size(), K = phi.cols();
  if (mean.size() != m || phi.rows() != m) throw std::invalid_argument("plot_fpca_modes: grid, mean and eigenfunctions disagree");
  if (K == 0 || ev.size() < K) throw std::invalid_argument("plot_fpca_modes: need one eigenvalue per component");
  if (!explained.empty() && explained.size() < K) throw std::invalid_argument("plot_fpca_modes: one explained fraction per component");
  auto layout = graphics::RLayout::create(1, K);
  for (std::size_t k = 0; k < K; ++k) {
    if (ev[k] < 0) throw std::invalid_argument("plot_fpca_modes: eigenvalues must be nonnegative");
    const double sd = std::sqrt(ev[k]);
    std::vector<double> up(m), down(m);
    double big = 0, at = grid.front();
    for (std::size_t j = 0; j < m; ++j) {
      up[j] = mean[j] + mult * sd * phi(j, k), down[j] = mean[j] - mult * sd * phi(j, k);
      if (std::abs(up[j] - mean[j]) > big) big = std::abs(up[j] - mean[j]), at = grid[j];
    }
    auto p = graphics::RPlot::create();
    p.lines(grid, mean, "mean", graphics::RGBA{17, 24, 39}, 2.4)
        .lines(grid, up, std::format("mean + {}·sd·φ", graphics::format_value(mult, 3)), graphics::RGBA{220, 38, 38}, 1.8)
        .points(grid, up, graphics::RGBA{220, 38, 38}, 3.0)
        .lines(grid, down, std::format("mean − {}·sd·φ", graphics::format_value(mult, 3)), graphics::RGBA{37, 99, 235}, 1.8)
        .points(grid, down, graphics::RGBA{37, 99, 235}, 3.0);
    double lo = 1e300, hi = -1e300;
    for (std::size_t j = 0; j < m; ++j) lo = std::min({lo, up[j], down[j], mean[j]}), hi = std::max({hi, up[j], down[j], mean[j]});
    p.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.45 * (hi - lo + 1e-12));  // legend headroom
    p.title(explained.empty() ? std::format("component {}", k + 1)
                              : std::format("component {} ({}% of variance)", k + 1, graphics::format_value(100 * explained[k], 3)))
        .subtitle(std::format("mean ± {}·sd: largest change {} at t = {}", graphics::format_value(mult, 3), graphics::format_value(big, 3),
                              graphics::format_value(at, 4)))
        .x_label("t").y_label("curve value");
    layout.add(p);
  }
  return layout;
}

graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const FunctionalPCAFit& fit, double mult) {
  return plot_fpca_modes(grid, fit.mean, fit.eigenfunctions, fit.eigenvalues, fit.explained_fraction, mult);
}

graphics::RPlot plot_fpca_scores(const linalg::DenseMatrix<double>& S, const std::vector<std::string>& labels, std::size_t cx, std::size_t cy) {
  const std::size_t n = S.rows();
  if (cx >= S.cols() || cy >= S.cols()) throw std::invalid_argument("plot_fpca_scores: component out of range");
  if (n < 2) throw std::invalid_argument("plot_fpca_scores: need at least two subjects");
  if (!labels.empty() && labels.size() != n) throw std::invalid_argument("plot_fpca_scores: one label per subject");
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = S(i, cx), y[i] = S(i, cy);
  const auto sd = [&](const std::vector<double>& v) {
    double m = 0, s = 0;
    for (double a : v) m += a;
    m /= static_cast<double>(n);
    for (double a : v) s += (a - m) * (a - m);
    return std::sqrt(s / static_cast<double>(n - 1));
  };
  auto p = graphics::RPlot::create();
  p.lines({0.0, 0.0}, {*std::ranges::min_element(y), *std::ranges::max_element(y)}, graphics::RGBA{203, 213, 225}, 1.0)
      .lines({*std::ranges::min_element(x), *std::ranges::max_element(x)}, {0.0, 0.0}, graphics::RGBA{203, 213, 225}, 1.0)
      .points(x, y, graphics::RGBA{37, 99, 235}, 5.0);
  const auto [x0, x1] = std::ranges::minmax(x);
  const double nudge = 0.02 * (x1 - x0 > 0 ? x1 - x0 : 1.0);
  for (std::size_t i = 0; i < n; ++i) p.text(x[i] + nudge, y[i], labels.empty() ? std::to_string(i + 1) : labels[i], graphics::RGBA{17, 24, 39}, 12.0, 0.0);
  p.title("Functional PCA scores").subtitle(std::format("{} subjects; score SD {} and {}", n, graphics::format_value(sd(x), 3), graphics::format_value(sd(y), 3)))
      .x_label(std::format("score on component {}", cx + 1)).y_label(std::format("score on component {}", cy + 1));
  return p;
}

graphics::RLayout plot_fpca_reconstruction(const std::vector<double>& grid, const linalg::DenseMatrix<double>& curves, const std::vector<double>& mean,
                                           const linalg::DenseMatrix<double>& phi, const linalg::DenseMatrix<double>& S,
                                           const std::vector<std::size_t>& subjects, const std::vector<std::size_t>& levels) {
  const std::size_t m = grid.size(), K = phi.cols();
  if (curves.cols() != m || mean.size() != m || phi.rows() != m || S.rows() != curves.rows() || S.cols() < K)
    throw std::invalid_argument("plot_fpca_reconstruction: sizes disagree");
  if (subjects.empty() || levels.empty()) throw std::invalid_argument("plot_fpca_reconstruction: need subjects and levels");
  const auto pal = graphics::class_palette();
  auto layout = graphics::RLayout::create(1, subjects.size());
  for (auto i : subjects) {
    if (i >= curves.rows()) throw std::invalid_argument("plot_fpca_reconstruction: subject out of range");
    std::vector<double> obs(m);
    for (std::size_t j = 0; j < m; ++j) obs[j] = curves(i, j);
    auto p = graphics::RPlot::create();
    std::string sub = "RMSE";
    for (std::size_t q = 0; q < levels.size(); ++q) {
      const auto k = levels[q];
      if (k > K) throw std::invalid_argument("plot_fpca_reconstruction: level exceeds the components");
      std::vector<double> r(mean);
      double sse = 0;
      for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t c = 0; c < k; ++c) r[j] += S(i, c) * phi(j, c);
        sse += (r[j] - obs[j]) * (r[j] - obs[j]);
      }
      p.lines(grid, r, std::format("k = {}", k), pal[q % pal.size()], 2.0);
      sub += std::format("{} k={}: {}", q ? ";" : "", k, graphics::format_value(std::sqrt(sse / static_cast<double>(m)), 3));
    }
    p.points(grid, obs, "observed", graphics::RGBA{17, 24, 39}, 4.5);
    p.title(std::format("subject {}", i + 1)).subtitle(sub).x_label("t").y_label("curve value");
    layout.add(p);
  }
  return layout;
}

} // namespace datamunge::fda
