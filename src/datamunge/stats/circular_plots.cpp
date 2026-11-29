/// @file circular_plots.cpp
/// @brief Rose diagram and circular density displays.

#include <datamunge/stats/circular_plots.hpp>

#include <datamunge/stats/circular.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

constexpr double kPi = std::numbers::pi;

/// exp(-x) I0(x), stable for large x.
double i0_scaled(double x) {
  if (x < 600) return std::cyl_bessel_i(0.0, x) * std::exp(-x);
  // Asymptotic expansion.
  return 1 / std::sqrt(2 * kPi * x) * (1 + 1 / (8 * x) + 9 / (128 * x * x));
}

/// Screen position of a data angle.
struct Frame {
  bool compass;
  double x(double a, double r) const { return compass ? r * std::sin(a) : r * std::cos(a); }
  double y(double a, double r) const { return compass ? r * std::cos(a) : r * std::sin(a); }
};

void circle(RPlot& p, double r, RGBA c, double w) {
  std::vector<double> x, y;
  for (int k = 0; k <= 180; ++k) x.push_back(r * std::cos(2 * kPi * k / 180)), y.push_back(r * std::sin(2 * kPi * k / 180));
  p.lines(x, y, c, w);
}

void frame_labels(RPlot& p, const Frame& f, double r) {
  const char* comp[4] = {"N", "E", "S", "W"};
  const char* math[4] = {"0", "π/2", "π", "3π/2"};
  for (int k = 0; k < 4; ++k) {
    const double a = k * kPi / 2;
    p.segments({f.x(a, 0)}, {f.y(a, 0)}, {f.x(a, r)}, {f.y(a, r)}, kLight, 0.8);
    p.text(f.x(a, r + 0.13), f.y(a, r + 0.13) - 0.04, f.compass ? comp[k] : math[k], kInk, 12);
  }
}

void mean_marks(RPlot& p, const Frame& f, const CircularSummary& s, double arc_r) {
  if (!std::isfinite(s.mean_direction)) return;
  const double m = s.mean_direction, R = s.resultant_length;
  p.arrows({0}, {0}, {f.x(m, R)}, {f.y(m, R)}, 0.12, kBlue, 2.4);
  if (std::isfinite(s.lower) && std::isfinite(s.upper)) {
    std::vector<double> x, y;
    for (int k = 0; k <= 60; ++k) {
      const double a = s.lower + (s.upper - s.lower) * k / 60;
      x.push_back(f.x(a, arc_r)), y.push_back(f.y(a, arc_r));
    }
    p.lines(x, y, kBlue, 4.0);
  }
}

void finish(RPlot& p, double lim) {
  p.x_label("").y_label("").x_limits(-lim, lim).y_limits(-lim, lim).aspect(1.0).hide_axes().show_grid(false);
}

std::string summary_text(const CircularSummary& s, double conf, bool compass) {
  const auto deg = [&](double a) {
    double d = a * 180 / kPi;
    if (compass || d < 0) d = std::fmod(d + 360, 360);
    return d;
  };
  std::string t = std::format("mean {:.0f}°, R = {:.2f}", deg(s.mean_direction), s.resultant_length);
  if (std::isfinite(s.lower) && std::isfinite(s.upper))
    t += std::format("; {:.0f}% arc {:.0f}° to {:.0f}°", 100 * conf, deg(s.lower), deg(s.upper));
  else t += "; interval undefined";
  return t;
}

} // namespace

double circular_kde_concentration(const std::vector<double>& angles) {
  if (angles.size() < 2) throw std::invalid_argument("circular_kde_concentration: need at least 2 angles");
  const double k = std::min(300.0, von_mises_fit(angles).concentration);
  if (!(k > 0)) return 1e-6;
  // I0(2k) / I0(k)^2 = scaled(2k) / scaled(k)^2 (the exponentials cancel).
  const double ratio = i0_scaled(2 * k) / (i0_scaled(k) * i0_scaled(k));
  return std::pow(3 * static_cast<double>(angles.size()) * k * k * ratio / (4 * std::sqrt(kPi)), 0.4);
}

std::vector<double> circular_kde(const std::vector<double>& angles, const std::vector<double>& at, double concentration) {
  if (angles.empty()) throw std::invalid_argument("circular_kde: no angles");
  if (!(concentration > 0)) throw std::invalid_argument("circular_kde: concentration must be positive");
  const double norm = 2 * kPi * static_cast<double>(angles.size()) * i0_scaled(concentration);
  std::vector<double> out;
  for (double t : at) {
    double s = 0;
    for (double a : angles) s += std::exp(concentration * (std::cos(t - a) - 1));
    out.push_back(s / norm);
  }
  return out;
}

RLayout plot_circular(const std::vector<double>& angles, const CircularPlotOptions& options) {
  if (angles.size() < 2) throw std::invalid_argument("plot_circular: need at least 2 angles");
  if (options.bins == 0) throw std::invalid_argument("plot_circular: zero bins");
  const Frame f{options.compass};
  const auto s = circular_summary(angles, options.confidence);
  // Rose diagram.
  const std::size_t b = options.bins;
  const double width = 2 * kPi / static_cast<double>(b);
  std::vector<double> count(b, 0.0);
  for (double a : angles) {
    double u = std::fmod(a, 2 * kPi);
    if (u < 0) u += 2 * kPi;
    count[std::min(b - 1, static_cast<std::size_t>(u / width))] += 1;
  }
  const double cmax = *std::ranges::max_element(count);
  auto rose = RPlot::create();
  circle(rose, 1.0, kLight, 1.0);
  for (std::size_t k = 0; k < b; ++k) {
    if (count[k] == 0) continue;
    const double r = std::sqrt(count[k] / cmax);
    std::vector<double> x{0}, y{0};
    for (int q = 0; q <= 12; ++q) {
      const double a = width * (static_cast<double>(k) + q / 12.0);
      x.push_back(f.x(a, r)), y.push_back(f.y(a, r));
    }
    rose.polygon(x, y, RGBA{148, 163, 184, 0.85}, true);
  }
  frame_labels(rose, f, 1.08);
  mean_marks(rose, f, s, 1.08);
  rose.title("Rose diagram")
      .subtitle(std::format("{} sectors, area ∝ count (largest {:g}); {}", b, cmax, summary_text(s, options.confidence, options.compass)));
  finish(rose, 1.4);
  // Density.
  const double nu = std::isfinite(options.kernel_concentration) ? options.kernel_concentration : circular_kde_concentration(angles);
  std::vector<double> grid;
  for (int k = 0; k <= 360; ++k) grid.push_back(2 * kPi * k / 360);
  const auto dens = circular_kde(angles, grid, nu);
  std::vector<double> vm;
  VonMisesFit fit;
  if (options.von_mises) {
    fit = von_mises_fit(angles);
    for (double t : grid)
      vm.push_back(std::exp(fit.concentration * (std::cos(t - fit.mean_direction) - 1)) / (2 * kPi * i0_scaled(fit.concentration)));
  }
  double dmax = *std::ranges::max_element(dens);
  for (double v : vm) dmax = std::max(dmax, v);
  auto dp = RPlot::create();
  circle(dp, 1.0, kInk, 1.2);
  std::vector<double> x, y;
  for (std::size_t k = 0; k < grid.size(); ++k) x.push_back(f.x(grid[k], 1 + dens[k] / dmax)), y.push_back(f.y(grid[k], 1 + dens[k] / dmax));
  dp.lines(x, y, std::format("kernel density (ν = {:.3g})", nu), kInk, 2.0);
  if (!vm.empty()) {
    std::vector<double> x0, y0, x1, y1;
    for (std::size_t k = 0; k + 1 < grid.size(); k += 2) {
      x0.push_back(f.x(grid[k], 1 + vm[k] / dmax)), y0.push_back(f.y(grid[k], 1 + vm[k] / dmax));
      x1.push_back(f.x(grid[k + 1], 1 + vm[k + 1] / dmax)), y1.push_back(f.y(grid[k + 1], 1 + vm[k + 1] / dmax));
    }
    dp.segments(x0, y0, x1, y1, kRed, 1.8);
  }
  // Data as dots just inside the circle, stacked inwards when they share a 2° cell.
  std::vector<int> stack(180, 0);
  std::vector<double> px, py;
  for (double a : angles) {
    double u = std::fmod(a, 2 * kPi);
    if (u < 0) u += 2 * kPi;
    const auto cell = std::min<std::size_t>(179, static_cast<std::size_t>(u / (2 * kPi) * 180));
    const double r = 0.95 - 0.045 * stack[cell]++;
    px.push_back(f.x(a, r)), py.push_back(f.y(a, r));
  }
  dp.points(px, py, RGBA{17, 24, 39, 0.7}, 3.0);
  frame_labels(dp, f, 2.08);
  if (std::isfinite(s.mean_direction))
    dp.arrows({0}, {0}, {f.x(s.mean_direction, s.resultant_length)}, {f.y(s.mean_direction, s.resultant_length)}, 0.12, kBlue, 2.4);
  dp.title("Circular density")
      .subtitle(vm.empty() ? std::format("radius 1 + density / max; n = {}", angles.size())
                           : std::format("radius 1 + density / max; red dashed: von Mises κ = {:.2f}", fit.concentration));
  finish(dp, 2.45);
  auto layout = RLayout::create(1, 2);
  layout.add(rose).add(dp);
  return layout;
}

} // namespace datamunge::stats
