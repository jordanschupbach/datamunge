/// @file hopfield_plots.cpp
/// @brief Weight-matrix heatmaps and per-decision recall energy.

#include <datamunge/algorithms/hopfield_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::algorithms {

graphics::RPlot plot_weight_matrix(const std::vector<std::vector<double>>& W, const std::string& title) {
  const std::size_t n = W.size();
  if (n == 0) throw std::invalid_argument("plot_weight_matrix: empty matrix");
  for (const auto& r : W)
    if (r.size() != n) throw std::invalid_argument("plot_weight_matrix: matrix must be square");
  double lo = 1e300, hi = -1e300, big = 0;
  std::size_t pos = 0;
  bool sym = true, diag = true;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      lo = std::min(lo, W[i][j]), hi = std::max(hi, W[i][j]), big = std::max(big, std::abs(W[i][j]));
      if (i != j) pos += W[i][j] > 0;
      if (std::abs(W[i][j] - W[j][i]) > 1e-12) sym = false;
      if (i == j && std::abs(W[i][i]) > 1e-12) diag = false;
    }
  const double off = n > 1 ? static_cast<double>(n * (n - 1)) : 1.0;
  auto p = graphics::heatmap(W, {.scale = graphics::ColorScale::diverging(-(big > 0 ? big : 1), big > 0 ? big : 1, 0.0),
                                  .color_bar_label = "weight", .cell_border = graphics::RGBA{255, 255, 255, 0}});
  std::string shape = sym ? (diag ? "symmetric, zero diagonal" : "symmetric, nonzero diagonal") : (diag ? "not symmetric" : "not symmetric, nonzero diagonal");
  p.title(title)
      .subtitle(std::format("{} units; {} to {}; {}% positive off the diagonal; {}", n, graphics::format_value(lo, 3),
                            graphics::format_value(hi, 3), graphics::format_value(100.0 * static_cast<double>(pos) / off, 3), shape))
      .x_label("unit j").y_label("unit i");
  return p;
}

EnergyPath hopfield_update_energies(const HopfieldRecallTrace& t) {
  EnergyPath p;
  p.sweep_length = t.initial_state.size();
  p.energy.push_back(t.initial_energy);
  for (const auto& sweep : t.sweeps)
    for (const auto& u : sweep.updates) {
      p.energy.push_back(p.energy.back() - static_cast<double>(u.after - u.before) * u.field);
      if (u.after != u.before) p.flips.push_back(p.energy.size() - 1);
    }
  return p;
}

graphics::RPlot plot_recall_energy(const EnergyPath& path, const std::string& title) {
  const auto& e = path.energy;
  if (e.empty()) throw std::invalid_argument("plot_recall_energy: empty energy path");
  for (auto f : path.flips)
    if (f == 0 || f >= e.size()) throw std::invalid_argument("plot_recall_energy: flip index out of range");
  std::vector<double> x(e.size());
  for (std::size_t k = 0; k < e.size(); ++k) x[k] = static_cast<double>(k);
  const auto [lo, hi] = std::ranges::minmax(e);
  const double pad = 0.08 * (hi - lo > 0 ? hi - lo : 1.0);
  auto p = graphics::RPlot::create();
  if (path.sweep_length > 0)
    for (std::size_t b = path.sweep_length; b < e.size(); b += path.sweep_length)
      p.lines({static_cast<double>(b), static_cast<double>(b)}, {lo - pad, hi + pad}, graphics::RGBA{203, 213, 225}, 1.0);
  p.lines(x, e, "energy", graphics::RGBA{37, 99, 235}, 2.0);
  std::vector<double> fx, fy;
  for (auto f : path.flips) fx.push_back(x[f]), fy.push_back(e[f]);
  if (!fx.empty()) p.points(fx, fy, "unit flipped", graphics::RGBA{220, 38, 38}, 5.0);
  std::size_t rises = 0;
  for (std::size_t k = 1; k < e.size(); ++k) rises += e[k] - e[k - 1] > 1e-9 * std::max(1.0, std::abs(e[k - 1]));
  p.y_limits(lo - pad, hi + 3 * pad)
      .title(title)
      .subtitle(std::format("energy {} to {} over {} decisions; {} flips; {}", graphics::format_value(e.front(), 4), graphics::format_value(e.back(), 4),
                            e.size() - 1, path.flips.size(), rises == 0 ? std::string("never increases") : std::format("increases at {} decisions", rises)))
      .x_label(path.sweep_length > 0 ? std::format("decision (grey lines: sweeps of {})", path.sweep_length) : std::string("decision"))
      .y_label("energy");
  return p;
}

} // namespace datamunge::algorithms
