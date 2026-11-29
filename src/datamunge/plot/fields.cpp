/// @file fields.cpp
/// @brief Vector fields, streamlines and biplot arrows.

#include <datamunge/plot/fields.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace datamunge::graphics {
namespace {

/// @brief Throws unless @p box is increasing and finite.
/// @param box {x_min, x_max, y_min, y_max}.
/// @param who Function name for the message.
/// @throws std::invalid_argument If the box is empty or nonfinite.
void require_box(const std::array<double, 4>& box, const char* who) {
  if (!(box[1] > box[0] && box[3] > box[2]) || !std::isfinite(box[0]) || !std::isfinite(box[1]) ||
      !std::isfinite(box[2]) || !std::isfinite(box[3]))
    throw std::invalid_argument(std::string(who) + ": box must be finite and increasing");
}

/// @brief Whether (x, y) lies inside @p box (edges included).
/// @param box {x_min, x_max, y_min, y_max}.
/// @param x Horizontal coordinate.
/// @param y Vertical coordinate.
/// @return True when inside.
bool inside(const std::array<double, 4>& box, double x, double y) {
  const double ex = 1e-12 * (box[1] - box[0]), ey = 1e-12 * (box[3] - box[2]);
  return x >= box[0] - ex && x <= box[1] + ex && y >= box[2] - ey && y <= box[3] + ey;
}

} // namespace

double add_vector_field(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n,
                        RGBA color, double fill) {
  require_box(box, "add_vector_field");
  n              = std::max<std::size_t>(n, 2);
  const double w = (box[1] - box[0]) / static_cast<double>(n), h = (box[3] - box[2]) / static_cast<double>(n);
  std::vector<double> x, y, u, v;
  double              longest = 0;
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      const double px = box[0] + (static_cast<double>(i) + 0.5) * w, py = box[2] + (static_cast<double>(j) + 0.5) * h;
      const auto   f  = field(px, py);
      if (!std::isfinite(f[0]) || !std::isfinite(f[1])) continue;
      x.push_back(px), y.push_back(py), u.push_back(f[0]), v.push_back(f[1]);
      longest = std::max(longest, std::hypot(f[0] / w, f[1] / h));
    }
  }
  const double scale = longest > 0 ? fill / longest : 1.0;
  for (auto& a : u) a *= scale;
  for (auto& a : v) a *= scale;
  if (!x.empty()) plot.arrows(x, y, u, v, 0.3, color, 1.2);
  plot.x_limits(box[0], box[1]).y_limits(box[2], box[3]);
  return scale;
}

std::array<std::vector<double>, 2> streamline(const VectorField2D& field, std::array<double, 2> start,
                                              const std::array<double, 4>& box, double step, std::size_t max_steps) {
  std::array<std::vector<double>, 2> path{{{start[0]}, {start[1]}}};
  if (!inside(box, start[0], start[1])) return path;
  double       x = start[0], y = start[1];
  const double tiny = 1e-9 * std::max(box[1] - box[0], box[3] - box[2]);
  for (std::size_t k = 0; k < max_steps; ++k) {
    const auto k1 = field(x, y);
    const auto k2 = field(x + 0.5 * step * k1[0], y + 0.5 * step * k1[1]);
    const auto k3 = field(x + 0.5 * step * k2[0], y + 0.5 * step * k2[1]);
    const auto k4 = field(x + step * k3[0], y + step * k3[1]);
    const double nx = x + step / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    const double ny = y + step / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    if (!std::isfinite(nx) || !std::isfinite(ny) || !inside(box, nx, ny)) break;
    if (std::hypot(nx - x, ny - y) < tiny) break;
    x = nx, y = ny;
    path[0].push_back(x), path[1].push_back(y);
  }
  return path;
}

std::size_t add_streamlines(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n,
                            RGBA color) {
  require_box(box, "add_streamlines");
  n = std::max<std::size_t>(n, 1);
  // Step so a unit-speed particle crosses a cell in about 40 steps.
  double vmax = 0;
  for (std::size_t j = 0; j < 9; ++j)
    for (std::size_t i = 0; i < 9; ++i) {
      const auto f = field(box[0] + (i + 0.5) * (box[1] - box[0]) / 9, box[2] + (j + 0.5) * (box[3] - box[2]) / 9);
      if (std::isfinite(f[0]) && std::isfinite(f[1])) vmax = std::max(vmax, std::hypot(f[0], f[1]));
    }
  const double span = std::min(box[1] - box[0], box[3] - box[2]);
  const double step = (vmax > 0 ? span / vmax : 1.0) / (40.0 * static_cast<double>(n));
  std::vector<double> hx, hy, hu, hv;
  std::size_t         drawn = 0;
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::array<double, 2> seed{box[0] + (static_cast<double>(i) + 0.5) * (box[1] - box[0]) / static_cast<double>(n),
                                       box[2] + (static_cast<double>(j) + 0.5) * (box[3] - box[2]) / static_cast<double>(n)};
      const auto back = streamline(field, seed, box, -step, 400);
      const auto fwd  = streamline(field, seed, box, step, 400);
      std::vector<double> lx(back[0].rbegin(), back[0].rend()), ly(back[1].rbegin(), back[1].rend());
      lx.insert(lx.end(), fwd[0].begin() + 1, fwd[0].end());
      ly.insert(ly.end(), fwd[1].begin() + 1, fwd[1].end());
      if (lx.size() < 2) continue;
      plot.lines(lx, ly, color, 1.2);
      ++drawn;
      if (fwd[0].size() > 3) {
        const std::size_t m = fwd[0].size() / 2;
        hx.push_back(fwd[0][m - 1]), hy.push_back(fwd[1][m - 1]);
        hu.push_back(fwd[0][m] - fwd[0][m - 1]), hv.push_back(fwd[1][m] - fwd[1][m - 1]);
      }
    }
  }
  // Arrow heads: tiny shafts with full-size heads scaled to a fraction of the box.
  for (std::size_t k = 0; k < hx.size(); ++k) {
    const double len = std::hypot(hu[k] / (box[1] - box[0]), hv[k] / (box[3] - box[2]));
    if (len > 0) hu[k] *= 0.025 / len, hv[k] *= 0.025 / len;
  }
  if (!hx.empty()) plot.arrows(hx, hy, hu, hv, 1.0, color, 1.2);
  plot.x_limits(box[0], box[1]).y_limits(box[2], box[3]);
  return drawn;
}

double biplot_scale(const std::vector<std::array<double, 2>>& scores, const std::vector<std::array<double, 2>>& loadings,
                    double share) {
  double smax = 0, lmax = 0;
  for (const auto& s : scores) smax = std::max(smax, std::hypot(s[0], s[1]));
  for (const auto& l : loadings) lmax = std::max(lmax, std::hypot(l[0], l[1]));
  return lmax > 0 && smax > 0 ? share * smax / lmax : 1.0;
}

RPlot& add_biplot_arrows(RPlot& plot, const std::vector<std::array<double, 2>>& loadings,
                         const std::vector<std::string>& labels, double scale, RGBA color) {
  if (labels.size() != loadings.size()) throw std::invalid_argument("add_biplot_arrows: one label per loading");
  if (loadings.empty()) return plot;
  std::vector<double> x0(loadings.size(), 0.0), y0(loadings.size(), 0.0), dx, dy;
  for (const auto& l : loadings) dx.push_back(scale * l[0]), dy.push_back(scale * l[1]);
  plot.arrows(x0, y0, dx, dy, 0.08, color, 1.5);
  for (std::size_t k = 0; k < loadings.size(); ++k) plot.text(dx[k] * 1.12, dy[k] * 1.12, labels[k], color, 12.0);
  return plot;
}

} // namespace datamunge::graphics
