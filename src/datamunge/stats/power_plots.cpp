/// @file power_plots.cpp
/// @brief Power curves and contour map.

#include <datamunge/stats/power_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RLayout plot_power(const PowerFunction& power, const std::vector<double>& effects,
                   const std::vector<std::size_t>& sample_sizes, double target, const std::string& effect_label,
                   const std::string& n_label) {
  if (effects.size() < 2 || !std::ranges::is_sorted(effects) || std::ranges::adjacent_find(effects) != effects.end())
    throw std::invalid_argument("plot_power: effects must be increasing with at least two values");
  if (sample_sizes.size() < 2 || !std::ranges::is_sorted(sample_sizes) ||
      std::ranges::adjacent_find(sample_sizes) != sample_sizes.end())
    throw std::invalid_argument("plot_power: sample sizes must be increasing with at least two values");
  if (!(target > 0 && target < 1)) throw std::invalid_argument("plot_power: target must lie in (0, 1)");
  const auto eval = [&](double e, std::size_t n) {
    const double v = power(e, n);
    if (!(v >= 0 && v <= 1)) throw std::invalid_argument("plot_power: power must lie in [0, 1]");
    return v;
  };
  const std::array<RGBA, 6> palette{RGBA{191, 219, 254}, RGBA{147, 197, 253}, RGBA{96, 165, 250}, RGBA{59, 130, 246},
                                    RGBA{37, 99, 235}, RGBA{30, 64, 175}};
  auto curves = RPlot::create();
  const double e0 = effects.front(), e1 = effects.back();
  curves.segments({e0}, {target}, {e1}, {target}, kRed, 1.0);
  const auto grid = linspace(e0, e1, 120);
  for (std::size_t k = 0; k < sample_sizes.size(); ++k) {
    std::vector<double> y;
    for (double e : grid) y.push_back(eval(e, sample_sizes[k]));
    const double t = sample_sizes.size() == 1 ? 1.0 : static_cast<double>(k) / static_cast<double>(sample_sizes.size() - 1);
    const RGBA c = palette[std::min<std::size_t>(palette.size() - 1, 1 + static_cast<std::size_t>(t * (palette.size() - 2) + 0.5))];
    curves.lines(grid, y, c, 2.2);
    // Label each curve above the plateau, where it first reaches power 0.95 (or near the right edge).
    std::size_t at = grid.size() - 1;
    for (std::size_t i = 0; i < grid.size(); ++i)
      if (y[i] >= 0.95) {
        at = i;
        break;
      }
    const RGBA ink{std::max(0, c.r - 60), std::max(0, c.g - 60), std::max(0, c.b - 40)};
    curves.text(std::min(grid[at], e1 - 0.06 * (e1 - e0)), 1.07, std::format("n = {}", sample_sizes[k]), ink, 11);
  }
  curves.title("Power curves")
      .subtitle(std::format("red line: target power {:g}; labels where each curve reaches 0.95", target))
      .x_label(effect_label)
      .y_label("Power")
      .x_limits(e0, e1)
      .y_limits(0, 1.18);
  // Contour map over an integer grid of sample sizes.
  const std::size_t nlo = sample_sizes.front(), nhi = sample_sizes.back();
  std::vector<double> nx;
  const std::size_t steps = std::min<std::size_t>(60, nhi - nlo);
  for (std::size_t i = 0; i <= steps; ++i) {
    const auto n = nlo + static_cast<std::size_t>(std::llround(static_cast<double>(i) * static_cast<double>(nhi - nlo) / static_cast<double>(steps)));
    if (nx.empty() || static_cast<double>(n) > nx.back()) nx.push_back(static_cast<double>(n));
  }
  const auto ey = linspace(e0, e1, 50);
  std::vector<std::vector<double>> z_image(nx.size(), std::vector<double>(ey.size()));  // z[x][y]
  std::vector<std::vector<double>> z_contour(ey.size(), std::vector<double>(nx.size()));  // z[y][x]
  for (std::size_t i = 0; i < nx.size(); ++i)
    for (std::size_t j = 0; j < ey.size(); ++j)
      z_image[i][j] = z_contour[j][i] = eval(ey[j], static_cast<std::size_t>(nx[i]));
  auto map = RPlot::create();
  map.image(nx, ey, z_image, graphics::viridis_colors(24), 0.0, 1.0);
  map.contour(nx, ey, z_contour, 0.5, RGBA{255, 255, 255}, 1.2)
      .contour(nx, ey, z_contour, 0.95, RGBA{255, 255, 255}, 1.2)
      .contour(nx, ey, z_contour, target, kRed, 2.6);
  map.title("Power map")
      .subtitle(std::format("contours at 0.5, {:g} (red) and 0.95; yellow = high power", target))
      .x_label(n_label)
      .y_label(effect_label);
  auto layout = RLayout::create(1, 2);
  layout.add(curves).add(map).size(1200, 480).fit_panels();
  return layout;
}

} // namespace datamunge::stats
