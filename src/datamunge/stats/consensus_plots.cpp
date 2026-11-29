/// @file consensus_plots.cpp
/// @brief Consensus matrix ordering, CDF, delta area and PAC.

#include <datamunge/stats/consensus_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

std::vector<std::size_t> consensus_order(const linalg::DenseMatrix<double>& M) {
  const std::size_t n = M.rows();
  if (n == 0 || M.cols() != n) throw std::invalid_argument("consensus_order: consensus must be nonempty and square");
  // Average linkage on 1 - M, tracking each cluster's leaf list (left then right).
  std::vector<std::vector<std::size_t>> members(n);
  for (std::size_t i = 0; i < n; ++i) members[i] = {i};
  std::vector<std::vector<double>> d(n, std::vector<double>(n, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) d[i][j] = i == j ? 0.0 : 1.0 - (std::isnan(M(i, j)) ? 0.0 : M(i, j));
  std::vector<char> alive(n, 1);
  for (std::size_t step = 1; step < n; ++step) {
    std::size_t a = n, b = n;
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i)
      if (alive[i])
        for (std::size_t j = i + 1; j < n; ++j)
          if (alive[j] && d[i][j] < best) best = d[i][j], a = i, b = j;
    const double na = static_cast<double>(members[a].size()), nb = static_cast<double>(members[b].size());
    for (std::size_t k = 0; k < n; ++k)
      if (alive[k] && k != a && k != b) d[a][k] = d[k][a] = (na * d[a][k] + nb * d[b][k]) / (na + nb);
    members[a].insert(members[a].end(), members[b].begin(), members[b].end());
    alive[b] = 0;
  }
  for (std::size_t i = 0; i < n; ++i)
    if (alive[i]) return members[i];
  return {};
}

std::pair<std::vector<double>, std::vector<double>> consensus_cdf(const linalg::DenseMatrix<double>& M) {
  if (M.rows() != M.cols()) throw std::invalid_argument("consensus_cdf: consensus must be square");
  std::vector<double> v;
  for (std::size_t i = 0; i < M.rows(); ++i)
    for (std::size_t j = i + 1; j < M.cols(); ++j)
      if (std::isfinite(M(i, j))) v.push_back(M(i, j));
  if (v.empty()) throw std::invalid_argument("consensus_cdf: no finite off-diagonal value");
  std::ranges::sort(v);
  std::vector<double> x, y;
  for (std::size_t i = 0; i < v.size(); ++i)
    if (i + 1 == v.size() || v[i + 1] != v[i]) x.push_back(v[i]), y.push_back(static_cast<double>(i + 1) / static_cast<double>(v.size()));
  return {x, y};
}

double consensus_cdf_area(const linalg::DenseMatrix<double>& M) {
  const auto [x, y] = consensus_cdf(M);
  double a = 0;
  for (std::size_t i = 1; i < x.size(); ++i) a += (x[i] - x[i - 1]) * y[i - 1];  // exact area under the right-continuous step
  return a;
}

std::vector<double> consensus_delta_area(const std::vector<double>& A) {
  if (A.empty()) throw std::invalid_argument("consensus_delta_area: no areas");
  std::vector<double> d{A[0]};
  double best = A[0];
  for (std::size_t k = 1; k < A.size(); ++k) {
    d.push_back(best > 0 ? (A[k] - best) / best : 0.0);
    best = std::max(best, A[k]);
  }
  return d;
}

double proportion_ambiguous(const linalg::DenseMatrix<double>& M, double lo, double hi) {
  if (!(lo < hi)) throw std::invalid_argument("proportion_ambiguous: lower must be below upper");
  if (M.rows() != M.cols()) throw std::invalid_argument("proportion_ambiguous: consensus must be square");
  std::size_t total = 0, mid = 0;
  for (std::size_t i = 0; i < M.rows(); ++i)
    for (std::size_t j = i + 1; j < M.cols(); ++j)
      if (std::isfinite(M(i, j))) ++total, mid += (M(i, j) > lo && M(i, j) < hi);
  if (total == 0) throw std::invalid_argument("proportion_ambiguous: no finite off-diagonal value");
  return static_cast<double>(mid) / static_cast<double>(total);
}

graphics::RPlot plot_consensus_matrix(const linalg::DenseMatrix<double>& M, const std::string& title, const std::vector<std::string>& names) {
  const auto order = consensus_order(M);
  const std::size_t n = M.rows();
  if (!names.empty() && names.size() != n) throw std::invalid_argument("plot_consensus_matrix: one name per observation");
  std::vector<std::vector<double>> z(n, std::vector<double>(n));
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b) z[a][b] = a == b ? 1.0 : (std::isnan(M(order[a], order[b])) ? 0.0 : M(order[a], order[b]));
  graphics::HeatmapOptions ho;
  ho.scale = graphics::ColorScale::sequential(0.0, 1.0, {{255, 255, 255}, {37, 99, 235}, {23, 37, 84}});
  ho.color_bar_label = "consensus";
  ho.cell_border = {255, 255, 255, n > 40 ? 0.0 : 1.0};
  if (!names.empty() && n <= 40)
    for (auto i : order) ho.row_labels.push_back(names[i]), ho.col_labels.push_back(names[i]);
  auto plot = graphics::heatmap(z, ho);
  plot.title(title).subtitle(std::format("{} observations; {:.1f}% of pairs ambiguous (0.1–0.9)", n, 100 * proportion_ambiguous(M)));
  if (names.empty() || n > 40) plot.x_label("observations, ordered").y_label("observations, ordered");
  return plot;
}

namespace {
void check_sets(const std::vector<std::size_t>& ks, const std::vector<linalg::DenseMatrix<double>>& ms, const char* who) {
  if (ks.empty() || ks.size() != ms.size()) throw std::invalid_argument(std::string(who) + ": one consensus matrix per cluster count");
}
} // namespace

graphics::RPlot plot_consensus_cdf(const std::vector<std::size_t>& ks, const std::vector<linalg::DenseMatrix<double>>& ms) {
  check_sets(ks, ms, "plot_consensus_cdf");
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  std::size_t best = 0;
  double best_pac = std::numeric_limits<double>::infinity();
  for (std::size_t q = 0; q < ks.size(); ++q) {
    const auto [x, y] = consensus_cdf(ms[q]);
    std::vector<double> sx{0.0}, sy{0.0};  // step function
    double prev = 0;
    for (std::size_t i = 0; i < x.size(); ++i) sx.push_back(x[i]), sy.push_back(prev), sx.push_back(x[i]), sy.push_back(y[i]), prev = y[i];
    sx.push_back(1.0), sy.push_back(1.0);
    const double pac = proportion_ambiguous(ms[q]);
    if (pac < best_pac) best_pac = pac, best = q;
    plot.lines(sx, sy, std::format("K = {} (PAC {})", ks[q], graphics::format_value(pac, 3)), pal[q % pal.size()], 2.0);
  }
  plot.x_limits(0, 1).y_limits(0, 1.02).title("Consensus CDF")
      .subtitle(std::format("lowest PAC at K = {} ({})", ks[best], graphics::format_value(best_pac, 3)))
      .x_label("consensus value").y_label("share of pairs at or below");
  return plot;
}

graphics::RPlot plot_consensus_delta_area(const std::vector<std::size_t>& ks, const std::vector<linalg::DenseMatrix<double>>& ms) {
  check_sets(ks, ms, "plot_consensus_delta_area");
  std::vector<double> areas, x;
  for (std::size_t q = 0; q < ks.size(); ++q) areas.push_back(consensus_cdf_area(ms[q])), x.push_back(static_cast<double>(ks[q]));
  const auto d = consensus_delta_area(areas);
  std::size_t stop = ks.size() - 1;
  for (std::size_t q = 1; q < d.size(); ++q)
    if (d[q] < 0.1) { stop = q - 1; break; }
  std::vector<std::string> ticks;
  for (auto k : ks) ticks.push_back(std::to_string(k));
  auto plot = graphics::RPlot::create();
  plot.lines(x, d, graphics::RGBA{37, 99, 235}, 2.0).points(x, d, "Δ(K)", graphics::RGBA{37, 99, 235}, 6.0)
      .lines({x.front(), x.back()}, {0.1, 0.1}, "Δ = 0.1", graphics::RGBA{148, 163, 184}, 1.2)
      .points({x[stop]}, {d[stop]}, std::format("K = {}", ks[stop]), graphics::RGBA{234, 88, 12}, 10.0);
  plot.x_ticks(x, ticks).title("Relative change in CDF area")
      .subtitle(std::format("Δ falls below 0.1 after K = {}", ks[stop])).x_label("clusters K").y_label("Δ(K)");
  return plot;
}

} // namespace datamunge::stats
