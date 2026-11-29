/// @file loss_landscape.cpp
/// @brief Loss slices and their plot.

#include <datamunge/plot/loss_landscape.hpp>
#include <datamunge/plot/palette.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<double> filter_normalized_direction(const std::vector<double>& w, const std::vector<ParameterGroup>& groups, std::uint64_t seed) {
  std::size_t total = 0;
  for (const auto& g : groups) total += g.size;
  if (total != w.size()) throw std::invalid_argument("filter_normalized_direction: group sizes must sum to the parameter count");
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal;
  std::vector<double> d(w.size(), 0.0);
  std::size_t at = 0;
  for (const auto& g : groups) {
    double wn = 0, dn = 0;
    for (std::size_t k = at; k < at + g.size; ++k) d[k] = normal(rng), wn += w[k] * w[k], dn += d[k] * d[k];
    const double scale = g.perturb && wn > 0 && dn > 0 ? std::sqrt(wn / dn) : 0.0;
    for (std::size_t k = at; k < at + g.size; ++k) d[k] *= scale;
    at += g.size;
  }
  return d;
}

namespace {
void check(const std::vector<double>& theta, const std::vector<double>& d) {
  if (theta.empty() || theta.size() != d.size()) throw std::invalid_argument("loss_landscape: directions must match the parameters");
}
} // namespace

std::vector<double> loss_slice(const LossAtParameters& loss, const std::vector<double>& theta, const std::vector<double>& d,
                               const std::vector<double>& alphas) {
  check(theta, d);
  std::vector<double> out, p(theta.size());
  for (double a : alphas) {
    for (std::size_t k = 0; k < p.size(); ++k) p[k] = theta[k] + a * d[k];
    out.push_back(loss(p));
  }
  return out;
}

std::vector<std::vector<double>> loss_surface(const LossAtParameters& loss, const std::vector<double>& theta, const std::vector<double>& d1,
                                              const std::vector<double>& d2, const std::vector<double>& alphas, const std::vector<double>& betas) {
  check(theta, d1);
  check(theta, d2);
  std::vector<std::vector<double>> z(alphas.size(), std::vector<double>(betas.size()));
  std::vector<double> p(theta.size());
  for (std::size_t i = 0; i < alphas.size(); ++i)
    for (std::size_t j = 0; j < betas.size(); ++j) {
      for (std::size_t k = 0; k < p.size(); ++k) p[k] = theta[k] + alphas[i] * d1[k] + betas[j] * d2[k];
      z[i][j] = loss(p);
    }
  return z;
}

RLayout plot_loss_landscape(const std::vector<double>& alphas, const std::vector<LossCurve>& curves, const std::vector<double>& ga,
                            const std::vector<double>& gb, const std::vector<std::vector<double>>& z, const LossLandscapeOptions& o) {
  if (alphas.empty() || curves.empty() || ga.size() < 2 || gb.size() < 2 || z.size() != ga.size())
    throw std::invalid_argument("plot_loss_landscape: need curves and a grid of at least 2 × 2");
  const auto zero = std::find(alphas.begin(), alphas.end(), 0.0);
  if (zero == alphas.end()) throw std::invalid_argument("plot_loss_landscape: alphas must contain 0");
  const std::size_t c0 = static_cast<std::size_t>(zero - alphas.begin());
  const auto check_value = [&](double v) {
    if (!std::isfinite(v) || (o.log_scale && v <= 0)) throw std::invalid_argument("plot_loss_landscape: losses must be finite (and positive on a log scale)");
  };
  // Left: curves. Rise = loss at the α closest to ±1 minus the centre, larger side.
  auto left = RPlot::create();
  const auto& palette = class_palette();
  std::string sub = std::format("at α = 0: {:.3g}; rise at |α| = 1:", curves[0].losses.at(c0));
  double lo = 1e300, hi = -1e300;
  for (std::size_t c = 0; c < curves.size(); ++c) {
    if (curves[c].losses.size() != alphas.size()) throw std::invalid_argument("plot_loss_landscape: one loss per alpha");
    for (double v : curves[c].losses) check_value(v), lo = std::min(lo, v), hi = std::max(hi, v);
    std::vector<double> ys = curves[c].losses;
    if (o.log_scale)
      for (auto& y : ys) y = std::log10(y);
    left.lines(alphas, ys, curves[c].name, palette[c % palette.size()], 2.2);
    std::size_t m = 0, p = 0;
    for (std::size_t i = 0; i < alphas.size(); ++i) {
      if (std::abs(alphas[i] + 1) < std::abs(alphas[m] + 1)) m = i;
      if (std::abs(alphas[i] - 1) < std::abs(alphas[p] - 1)) p = i;
    }
    const double rise = std::max(curves[c].losses[m], curves[c].losses[p]) - curves[c].losses[c0];
    if (c < 4) sub += std::format("{} {:.3g}", c ? "," : "", rise);
  }
  const double ylo = o.log_scale ? std::log10(lo) : lo, yhi = o.log_scale ? std::log10(hi) : hi, span = yhi - ylo > 0 ? yhi - ylo : 1.0;
  left.lines({0, 0}, {ylo, yhi}, "", RGBA{100, 116, 139, 0.6}, 1.0).y_limits(ylo - 0.05 * span, yhi + 0.35 * span);
  if (o.log_scale) {
    const auto t = log10_ticks(lo, hi);
    left.y_ticks(t.positions, t.labels);
  }
  left.title("1-D slices").subtitle(sub).x_label("α (multiples of the filter-normalised direction)")
      .y_label(o.log_scale ? o.loss_label + " (log scale)" : o.loss_label);
  // Right: surface.
  std::vector<std::vector<double>> shown = z;
  double zmin = 1e300, zmax = -1e300, ma = 0, mb = 0, centre = std::nan("");
  for (std::size_t i = 0; i < ga.size(); ++i) {
    if (z[i].size() != gb.size()) throw std::invalid_argument("plot_loss_landscape: surface must be grid_alphas × grid_betas");
    for (std::size_t j = 0; j < gb.size(); ++j) {
      check_value(z[i][j]);
      if (z[i][j] < zmin) zmin = z[i][j], ma = ga[i], mb = gb[j];
      zmax = std::max(zmax, z[i][j]);
      if (ga[i] == 0 && gb[j] == 0) centre = z[i][j];
      if (o.log_scale) shown[i][j] = std::log10(z[i][j]);
    }
  }
  if (std::isnan(centre)) throw std::invalid_argument("plot_loss_landscape: the grid must contain (0, 0)");
  const double a = o.log_scale ? std::log10(zmin) : zmin, b = o.log_scale ? std::log10(zmax) : zmax;
  std::vector<double> levels;
  const std::size_t n = std::max<std::size_t>(o.levels, 2);
  for (std::size_t k = 0; k <= n; ++k) levels.push_back(a + (b - a) * static_cast<double>(k) / static_cast<double>(n));
  if (!(b > a)) levels = {a - 0.5, a + 0.5};
  auto right = RPlot::create();
  const auto scale = ColorScale::sequential(levels.front(), levels.back());
  add_filled_contours(right, ga, gb, shown,
                      {.levels = levels, .scale = scale, .draw_lines = true, .line_color = RGBA{255, 255, 255, 0.45}, .line_width = 0.7});
  // The trained point, unlabelled so no legend box covers the surface.
  right.points({0}, {0}, "", RGBA{255, 255, 255}, 9).points({0}, {0}, "", RGBA{15, 23, 42}, 5);
  ColorBarOptions bar{.label = o.log_scale ? "log10 " + o.loss_label : o.loss_label};
  if (o.log_scale) {
    // Whole powers of ten, so tick k reads as a loss of 10^k.
    for (double k = std::ceil(levels.front()); k <= levels.back(); ++k) bar.ticks.push_back(k);
    if (bar.ticks.size() < 2) bar.ticks = {};
    else bar.digits = 0;
  }
  add_color_bar(right, scale, bar);
  right.title("2-D slice")
      .subtitle(std::format("centre {:.3g}; grid minimum {:.3g} at ({}, {})", centre, zmin, format_value(ma, 3), format_value(mb, 3)))
      .x_label("α (direction 1)").y_label("β (direction 2)");
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).title(o.title);
  return layout;
}

} // namespace datamunge::graphics
