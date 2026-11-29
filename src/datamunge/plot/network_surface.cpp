/// @file network_surface.cpp
/// @brief Probability surface and hidden-unit boundaries.

#include <datamunge/plot/network_surface.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

std::optional<std::array<double, 4>> clip_line_to_box(double a, double b, double c, const std::array<double, 4>& box) {
  if (a == 0 && b == 0) return std::nullopt;
  std::vector<std::array<double, 2>> hits;
  const auto add = [&](double px, double py) {
    const double ex = 1e-12 * (box[1] - box[0] + 1), ey = 1e-12 * (box[3] - box[2] + 1);
    if (px < box[0] - ex || px > box[1] + ex || py < box[2] - ey || py > box[3] + ey) return;
    for (const auto& h : hits)
      if (std::abs(h[0] - px) <= ex && std::abs(h[1] - py) <= ey) return;
    hits.push_back({px, py});
  };
  if (b != 0)
    for (double px : {box[0], box[1]}) add(px, -(a * px + c) / b);
  if (a != 0)
    for (double py : {box[2], box[3]}) add(-(b * py + c) / a, py);
  if (hits.size() < 2) return std::nullopt;
  return std::array<double, 4>{hits[0][0], hits[0][1], hits[1][0], hits[1][1]};
}

RPlot plot_network_surface(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                           const std::function<double(double, double)>& probability, const FirstLayer& L, const NetworkSurfaceOptions& o) {
  if (x.empty() || x.size() != y.size() || x.size() != labels.size()) throw std::invalid_argument("plot_network_surface: need equal nonempty x, y and labels");
  if (L.w1.size() != L.w0.size() || L.bias.size() != L.w0.size()) throw std::invalid_argument("plot_network_surface: one weight pair and bias per unit");
  if (o.grid < 2) throw std::invalid_argument("plot_network_surface: grid needs at least 2 points");
  const auto [x0, x1] = std::minmax_element(x.begin(), x.end());
  const auto [y0, y1] = std::minmax_element(y.begin(), y.end());
  const double px = o.padding * (*x1 - *x0 + 1e-12), py = o.padding * (*y1 - *y0 + 1e-12);
  const std::array<double, 4> box{*x0 - px, *x1 + px, *y0 - py, *y1 + py};
  std::vector<double> gx(o.grid), gy(o.grid);
  for (std::size_t i = 0; i < o.grid; ++i) {
    gx[i] = box[0] + (box[1] - box[0]) * double(i) / double(o.grid - 1);
    gy[i] = box[2] + (box[3] - box[2]) * double(i) / double(o.grid - 1);
  }
  const auto checked = [&](double a, double b) {
    const double p = probability(a, b);
    if (!(p >= 0 && p <= 1)) throw std::invalid_argument("plot_network_surface: probabilities must lie in [0, 1]");
    return p;
  };
  std::vector<std::vector<double>> z(o.grid, std::vector<double>(o.grid));
  for (std::size_t i = 0; i < o.grid; ++i)
    for (std::size_t j = 0; j < o.grid; ++j) z[i][j] = checked(gx[i], gy[j]);
  std::size_t correct = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (labels[i] != 0 && labels[i] != 1) throw std::invalid_argument("plot_network_surface: labels must be 0 or 1");
    correct += (checked(x[i], y[i]) >= 0.5) == (labels[i] == 1);
  }
  // Blue (class 0) to white to orange (class 1), banded every 0.1.
  const auto scale = ColorScale::diverging(0.0, 1.0, 0.5, {{37, 99, 235}, {248, 250, 252}, {234, 88, 12}});
  std::vector<double> levels;
  for (int k = 0; k <= 10; ++k) levels.push_back(k / 10.0);
  auto p = RPlot::create();
  add_filled_contours(p, gx, gy, z, {.levels = levels, .scale = scale, .draw_lines = false});
  // RPlot::contour indexes z[y][x]; the filled bands use z[x][y].
  std::vector<std::vector<double>> zt(o.grid, std::vector<double>(o.grid));
  for (std::size_t i = 0; i < o.grid; ++i)
    for (std::size_t j = 0; j < o.grid; ++j) zt[j][i] = z[i][j];
  p.contour(gx, gy, zt, 0.5, RGBA{15, 23, 42}, 2.4);
  std::size_t crossing = 0;
  for (std::size_t k = 0; k < L.w0.size(); ++k) {
    // In raw coordinates: (w0/s0) x + (w1/s1) y + (bias − w0 m0/s0 − w1 m1/s1) = 0.
    const double a = L.w0[k] / L.scale[0], b = L.w1[k] / L.scale[1], c = L.bias[k] - a * L.shift[0] - b * L.shift[1];
    if (const auto s = clip_line_to_box(a, b, c, box)) {
      p.lines({(*s)[0], (*s)[2]}, {(*s)[1], (*s)[3]}, crossing ? "" : "hidden-unit boundaries", RGBA{71, 85, 105, 0.55}, 0.9);
      ++crossing;
    }
  }
  std::vector<double> ax, ay, bx, by;
  for (std::size_t i = 0; i < x.size(); ++i) (labels[i] ? bx : ax).push_back(x[i]), (labels[i] ? by : ay).push_back(y[i]);
  p.points(ax, ay, o.class_names[0], RGBA{29, 78, 216}, 4.5).points(bx, by, o.class_names[1], RGBA{194, 65, 12}, 4.5);
  p.x_limits(box[0], box[1]).y_limits(box[2], box[3]);
  const std::size_t U = L.w0.size();
  p.title(o.title)
      .subtitle(std::format("{} hidden unit{}, {} cross{} the plot; training accuracy {}%", U, U == 1 ? "" : "s", crossing, crossing == 1 ? "es" : "",
                            format_value(100.0 * double(correct) / double(x.size()), 1)))
      .x_label(o.x_label).y_label(o.y_label);
  return p;
}

} // namespace datamunge::graphics
