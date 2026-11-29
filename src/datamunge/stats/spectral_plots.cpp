/// @file spectral_plots.cpp
/// @brief Laplacian spectrum, eigengap, affinity heatmap and spectral embedding plots.

#include <datamunge/stats/spectral_plots.hpp>

#include <datamunge/linalg/eigen.hpp>
#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

std::vector<double> normalized_laplacian_spectrum(const linalg::DenseMatrix<double>& W) {
  const std::size_t n = W.rows();
  if (n == 0 || W.cols() != n) throw std::invalid_argument("normalized_laplacian_spectrum: affinity must be nonempty and square");
  std::vector<double> deg(n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      if (W(i, j) < 0 || !std::isfinite(W(i, j))) throw std::invalid_argument("normalized_laplacian_spectrum: weights must be finite and nonnegative");
      if (std::abs(W(i, j) - W(j, i)) > 1e-12 * (1 + std::abs(W(i, j)))) throw std::invalid_argument("normalized_laplacian_spectrum: affinity must be symmetric");
      if (i != j) deg[i] += W(i, j);
    }
  linalg::DenseMatrix<double> L(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      if (i == j) L(i, j) = deg[i] > 0 ? 1.0 : 0.0;
      else if (deg[i] > 0 && deg[j] > 0) L(i, j) = -W(i, j) / std::sqrt(deg[i] * deg[j]);
    }
  auto v = linalg::symmetric_eigen(L).eigenvalues;
  for (auto& x : v) x = std::max(0.0, x);  // round-off below zero
  std::ranges::sort(v);
  return v;
}

std::size_t eigengap_index(const std::vector<double>& v, std::size_t max_k) {
  if (v.size() < 2) throw std::invalid_argument("eigengap_index: need at least two eigenvalues");
  max_k = std::clamp<std::size_t>(max_k, 1, v.size() - 1);
  std::size_t best = 1;
  for (std::size_t k = 1; k <= max_k; ++k)
    if (v[k] - v[k - 1] > v[best] - v[best - 1]) best = k;
  return best;
}

graphics::RPlot plot_eigengap(const std::vector<double>& v, std::size_t max_k) {
  const std::size_t k = eigengap_index(v, max_k);
  const std::size_t shown = std::min(v.size(), std::clamp<std::size_t>(max_k, 1, v.size() - 1) + 1);
  std::vector<double> idx(shown), val(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(shown));
  std::iota(idx.begin(), idx.end(), 1.0);
  std::vector<std::string> ticks;
  for (double i : idx) ticks.push_back(graphics::format_value(i, 4));
  auto plot = graphics::RPlot::create();
  plot.lines(idx, val, graphics::RGBA{37, 99, 235}, 1.6).points(idx, val, "eigenvalue", graphics::RGBA{37, 99, 235}, 6.0);
  const double mid = static_cast<double>(k) + 0.5;
  plot.lines({mid, mid}, {v[k - 1], v[k]}, "largest gap", graphics::RGBA{234, 88, 12}, 3.0);
  plot.x_ticks(idx, ticks).y_limits(0, 1.3 * std::max(val.back(), 1e-12)).title("Eigenvalue gap")
      .subtitle(std::format("gap after λ{} ({} → {}): suggests {} cluster{}", k, graphics::format_value(v[k - 1], 3),
                            graphics::format_value(v[k], 3), k, k == 1 ? "" : "s"))
      .x_label("index").y_label("normalized Laplacian eigenvalue");
  return plot;
}

graphics::RPlot plot_affinity_matrix(const linalg::DenseMatrix<double>& W, const std::vector<std::size_t>& labels, const std::vector<std::string>& names) {
  const std::size_t n = W.rows();
  if (W.cols() != n || labels.size() != n) throw std::invalid_argument("plot_affinity_matrix: square affinity and one label per vertex required");
  if (!names.empty() && names.size() != n) throw std::invalid_argument("plot_affinity_matrix: one name per vertex");
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, {}, [&](std::size_t i) { return labels[i]; });
  std::vector<std::vector<double>> z(n, std::vector<double>(n));
  double within = 0, between = 0;
  std::size_t nw = 0, nb = 0;
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b) {
      z[a][b] = W(order[a], order[b]);
      if (a == b) continue;
      (labels[order[a]] == labels[order[b]] ? (within += z[a][b], ++nw) : (between += z[a][b], ++nb));
    }
  graphics::HeatmapOptions ho;
  ho.color_bar_label = "affinity";
  ho.cell_border = {255, 255, 255, n > 40 ? 0.0 : 1.0};
  if (!names.empty() && n <= 40)
    for (auto i : order) ho.row_labels.push_back(names[i]), ho.col_labels.push_back(names[i]);
  auto plot = graphics::heatmap(z, ho);
  // Block boundaries between consecutive clusters.
  for (std::size_t a = 1; a < n; ++a)
    if (labels[order[a]] != labels[order[a - 1]]) {
      const double cut = static_cast<double>(a) - 0.5;
      plot.lines({cut, cut}, {-0.5, static_cast<double>(n) - 0.5}, graphics::RGBA{234, 88, 12}, 2.6);
      plot.lines({-0.5, static_cast<double>(n) - 0.5}, {static_cast<double>(n) - 1 - cut, static_cast<double>(n) - 1 - cut}, graphics::RGBA{234, 88, 12}, 2.6);
    }
  plot.title("Affinity matrix, grouped by cluster")
      .subtitle(std::format("mean affinity within clusters {}, between clusters {}", graphics::format_value(nw ? within / static_cast<double>(nw) : 0.0, 3),
                            graphics::format_value(nb ? between / static_cast<double>(nb) : 0.0, 3)));
  return plot;
}

graphics::RPlot plot_spectral_embedding(const SpectralClusteringFit& fit, std::size_t cx, std::size_t cy, const std::vector<std::string>& names) {
  const auto& E = fit.embedding;
  if (cx >= E.cols() || cy >= E.cols()) throw std::invalid_argument("plot_spectral_embedding: embedding column out of range");
  if (!names.empty() && names.size() != E.rows()) throw std::invalid_argument("plot_spectral_embedding: one name per point");
  const auto pal = graphics::class_palette();
  std::size_t K = 0;
  for (auto l : fit.labels) K = std::max(K, l + 1);
  auto plot = graphics::RPlot::create();
  std::vector<double> ux, uy;
  for (int s = 0; s <= 96; ++s) ux.push_back(std::cos(2 * std::numbers::pi * s / 96)), uy.push_back(std::sin(2 * std::numbers::pi * s / 96));
  plot.lines(ux, uy, graphics::RGBA{203, 213, 225}, 1.0);
  for (std::size_t k = 0; k < K; ++k) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < E.rows(); ++i)
      if (fit.labels[i] == k) px.push_back(E(i, cx)), py.push_back(E(i, cy));
    plot.points(px, py, std::format("cluster {}", k + 1), pal[k % pal.size()], 6.0);
  }
  if (!names.empty() && E.rows() <= 40)
    for (std::size_t i = 0; i < E.rows(); ++i) plot.text(E(i, cx) * 1.12, E(i, cy) * 1.12, names[i], graphics::RGBA{51, 65, 85}, 12.0);
  plot.aspect(1.0).x_limits(-1.25, 1.25).y_limits(-1.25, 1.25).title("Spectral embedding")
      .subtitle(std::format("{} cluster{}; columns {} and {} of the embedding", K, K == 1 ? "" : "s", cx + 1, cy + 1))
      .x_label(std::format("eigenvector {}", cx + 1)).y_label(std::format("eigenvector {}", cy + 1));
  return plot;
}

} // namespace datamunge::stats
