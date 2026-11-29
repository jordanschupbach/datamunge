/// @file recommender_plots.cpp
/// @brief Latent-factor maps and precision at k.

#include <datamunge/stats/recommender_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

graphics::RPlot plot_latent_factors(const linalg::DenseMatrix<double>& U, const linalg::DenseMatrix<double>& V, const LatentFactorPlotOptions& o) {
  if (U.rows() == 0 || V.rows() == 0 || U.cols() != V.cols()) throw std::invalid_argument("plot_latent_factors: need users and items of the same rank");
  const std::size_t d = V.cols();
  if (o.factor_x >= d || o.factor_y >= d) throw std::invalid_argument("plot_latent_factors: factor out of range");
  if ((!o.item_values.empty() && o.item_values.size() != V.rows()) || (!o.item_labels.empty() && o.item_labels.size() != V.rows()))
    throw std::invalid_argument("plot_latent_factors: one value and label per item");
  std::vector<double> ux, uy, vx, vy;
  for (std::size_t i = 0; i < U.rows(); ++i) ux.push_back(U(i, o.factor_x)), uy.push_back(U(i, o.factor_y));
  double shown = 0, total = 0;
  for (std::size_t j = 0; j < V.rows(); ++j) {
    vx.push_back(V(j, o.factor_x)), vy.push_back(V(j, o.factor_y));
    for (std::size_t c = 0; c < d; ++c) total += V(j, c) * V(j, c);
    shown += V(j, o.factor_x) * V(j, o.factor_x) + (o.factor_y != o.factor_x ? V(j, o.factor_y) * V(j, o.factor_y) : 0.0);
  }
  auto p = graphics::RPlot::create();
  double lo_x = 0, hi_x = 0, lo_y = 0, hi_y = 0;
  for (const auto* v : {&ux, &vx}) {
    const auto [a, b] = std::ranges::minmax(*v);
    lo_x = std::min(lo_x, a), hi_x = std::max(hi_x, b);
  }
  for (const auto* v : {&uy, &vy}) {
    const auto [a, b] = std::ranges::minmax(*v);
    lo_y = std::min(lo_y, a), hi_y = std::max(hi_y, b);
  }
  p.lines({lo_x, hi_x}, {0.0, 0.0}, graphics::RGBA{226, 232, 240}, 1.0).lines({0.0, 0.0}, {lo_y, hi_y}, graphics::RGBA{226, 232, 240}, 1.0);
  p.points(ux, uy, "users", graphics::RGBA{148, 163, 184}, 3.5);
  // Fix the window before any colour bar, which otherwise widens the x range.
  const double px = 0.06 * (hi_x - lo_x > 0 ? hi_x - lo_x : 1.0), py = 0.06 * (hi_y - lo_y > 0 ? hi_y - lo_y : 1.0);
  p.x_limits(lo_x - px, hi_x + px).y_limits(lo_y - py, hi_y + 4 * py);
  if (o.item_values.empty()) {
    p.points(vx, vy, "items", graphics::RGBA{234, 88, 12}, 6.0);
  } else {
    const auto [a, b] = std::ranges::minmax(o.item_values);
    const auto scale = graphics::ColorScale::sequential(a, b > a ? b : a + 1);
    std::vector<graphics::RGBA> col;
    for (double v : o.item_values) col.push_back(scale(v));
    p.points_colored(vx, vy, col, 6.0);
    graphics::add_color_bar(p, scale, {.label = o.item_value_label});
  }
  const double nudge = 0.015 * (hi_x - lo_x > 0 ? hi_x - lo_x : 1.0);
  for (std::size_t j = 0; j < o.item_labels.size(); ++j) p.text(vx[j] + nudge, vy[j], o.item_labels[j], graphics::RGBA{17, 24, 39}, 11.0, 0.0);
  p.title(o.title)
      .subtitle(std::format("{} users, {} items, rank {}; these factors hold {}% of the item-factor sum of squares", U.rows(), V.rows(), d,
                            std::format("{:.1f}", total > 0 ? 100 * shown / total : 0.0)))
      .x_label(std::format("factor {}", o.factor_x + 1)).y_label(std::format("factor {}", o.factor_y + 1));
  return p;
}

PrecisionAtK precision_at_k(const std::string& name, const std::vector<std::vector<double>>& S, const std::vector<std::vector<int>>& R, std::size_t K) {
  if (S.size() != R.size()) throw std::invalid_argument("precision_at_k: one relevance list per user");
  if (K == 0) throw std::invalid_argument("precision_at_k: max_k must be positive");
  PrecisionAtK out{name, std::vector<double>(K, 0.0), std::vector<std::size_t>(K, 0)};
  for (std::size_t u = 0; u < S.size(); ++u) {
    if (S[u].size() != R[u].size()) throw std::invalid_argument("precision_at_k: scores and relevance differ in length");
    for (double s : S[u])
      if (!std::isfinite(s)) throw std::invalid_argument("precision_at_k: scores must be finite");
    std::vector<std::size_t> o(S[u].size());
    std::iota(o.begin(), o.end(), std::size_t{0});
    std::ranges::stable_sort(o, [&](auto a, auto b) { return S[u][a] > S[u][b]; });
    std::size_t hits = 0;
    for (std::size_t k = 1; k <= std::min(K, o.size()); ++k) {
      hits += R[u][o[k - 1]] != 0;
      out.precision[k - 1] += static_cast<double>(hits) / static_cast<double>(k);
      ++out.users[k - 1];
    }
  }
  for (std::size_t k = 0; k < K; ++k) out.precision[k] = out.users[k] ? out.precision[k] / static_cast<double>(out.users[k]) : std::nan("");
  return out;
}

graphics::RPlot plot_precision_at_k(const std::vector<PrecisionAtK>& curves, double baseline) {
  if (curves.empty()) throw std::invalid_argument("plot_precision_at_k: no curves");
  const std::size_t K = curves.front().precision.size();
  for (const auto& c : curves)
    if (c.precision.size() != K) throw std::invalid_argument("plot_precision_at_k: curves differ in length");
  const auto pal = graphics::class_palette();
  auto p = graphics::RPlot::create();
  std::size_t last = 0;
  for (std::size_t k = 0; k < K; ++k) {
    bool all = true;
    for (const auto& c : curves) all = all && std::isfinite(c.precision[k]);
    if (all) last = k + 1;
  }
  std::string sub = last ? std::format("at k = {}:", last) : std::string("no k defined for every curve");
  for (std::size_t q = 0; q < curves.size(); ++q) {
    std::vector<double> x, y;
    for (std::size_t k = 0; k < K; ++k)
      if (std::isfinite(curves[q].precision[k])) x.push_back(static_cast<double>(k + 1)), y.push_back(curves[q].precision[k]);
    if (x.empty()) continue;
    p.lines(x, y, curves[q].name, pal[q % pal.size()], 2.0).points(x, y, pal[q % pal.size()], 4.0);
    if (last) sub += std::format("{} {} {}", q ? ";" : "", curves[q].name, graphics::format_value(curves[q].precision[last - 1], 3));
  }
  if (std::isfinite(baseline)) {
    p.lines({1.0, static_cast<double>(K)}, {baseline, baseline}, "chance", graphics::RGBA{100, 116, 139}, 1.4);
    sub += std::format("; chance {}", graphics::format_value(baseline, 3));
  }
  double top = std::isfinite(baseline) ? baseline : 0.0;
  for (const auto& c : curves)
    for (double v : c.precision)
      if (std::isfinite(v)) top = std::max(top, v);
  p.y_limits(0.0, std::min(1.35, std::max(0.1, 1.6 * top))).title("Precision at k").subtitle(sub).x_label("k (items recommended)").y_label("precision");
  return p;
}

} // namespace datamunge::stats
