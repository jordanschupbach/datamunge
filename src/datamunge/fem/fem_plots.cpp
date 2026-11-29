/// @file fem_plots.cpp
/// @brief Implementation of the finite-element figures.

#include <datamunge/fem/fem_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::fem {

namespace g = graphics;

namespace {
std::string compact(double v) {
  const double a = std::abs(v);
  return a != 0 && (a < 1e-3 || a >= 1e6) ? std::format("{:.2e}", v) : g::format_value(v, 3);
}
double area(const Mesh2D& m, const geometry::Triangle& t) {
  const auto &a = m.nodes[t.a], &b = m.nodes[t.b], &c = m.nodes[t.c];
  return 0.5 * std::abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
}
void check(const Mesh2D& m, const std::vector<double>& u, const char* who) {
  if (m.nodes.empty() || m.triangles.empty()) throw std::invalid_argument(std::string(who) + ": empty mesh");
  if (u.size() != m.nodes.size()) throw std::invalid_argument(std::string(who) + ": one value per mesh node");
  for (const auto& t : m.triangles)
    if (t.a >= m.nodes.size() || t.b >= m.nodes.size() || t.c >= m.nodes.size()) throw std::invalid_argument(std::string(who) + ": triangle refers to a missing node");
}
}  // namespace

std::vector<double> element_l2_errors(const Mesh2D& m, const std::vector<double>& u, const std::function<double(double, double)>& exact) {
  check(m, u, "element_l2_errors");
  std::vector<double> out;
  for (const auto& t : m.triangles) {
    const std::size_t v[3]{t.a, t.b, t.c};
    double s = 0;
    for (int e = 0; e < 3; ++e) {
      const auto i = v[e], j = v[(e + 1) % 3];
      const double x = 0.5 * (m.nodes[i].x + m.nodes[j].x), y = 0.5 * (m.nodes[i].y + m.nodes[j].y);
      const double d = 0.5 * (u[i] + u[j]) - exact(x, y);
      s += d * d;
    }
    out.push_back(std::sqrt(area(m, t) / 3 * s));
  }
  return out;
}

g::RLayout plot_fem_2d(const Mesh2D& m, const std::vector<double>& u, const FEMPlotOptions& o) {
  check(m, u, "plot_fem_2d");
  for (int b : o.boundary)
    if (b < 0 || std::size_t(b) >= m.nodes.size()) throw std::invalid_argument("plot_fem_2d: boundary node out of range");
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  for (const auto& p : m.nodes) xlo = std::min(xlo, p.x), xhi = std::max(xhi, p.x), ylo = std::min(ylo, p.y), yhi = std::max(yhi, p.y);
  const double sx = std::max(xhi - xlo, 1e-12), sy = std::max(yhi - ylo, 1e-12);
  // Mesh panel and angle statistics.
  auto mesh = g::RPlot::create();
  std::vector<double> x0, y0, x1, y1;
  double amin = 180, amax = 0;
  for (const auto& t : m.triangles) {
    if (!(area(m, t) > 0)) throw std::invalid_argument("plot_fem_2d: degenerate triangle");
    const std::size_t v[3]{t.a, t.b, t.c};
    for (int e = 0; e < 3; ++e) {
      const auto &p = m.nodes[v[e]], &q = m.nodes[v[(e + 1) % 3]], &r = m.nodes[v[(e + 2) % 3]];
      x0.push_back(p.x), y0.push_back(p.y), x1.push_back(q.x), y1.push_back(q.y);
      const double ax = q.x - p.x, ay = q.y - p.y, bx = r.x - p.x, by = r.y - p.y;
      const double ang = std::acos(std::clamp((ax * bx + ay * by) / (std::hypot(ax, ay) * std::hypot(bx, by)), -1.0, 1.0)) * 180 / std::numbers::pi;
      amin = std::min(amin, ang), amax = std::max(amax, ang);
    }
  }
  mesh.segments(x0, y0, x1, y1, g::RGBA{71, 85, 105}, 0.8);
  std::vector<double> nx, ny, bx, by;
  for (const auto& p : m.nodes) nx.push_back(p.x), ny.push_back(p.y);
  mesh.points(nx, ny, g::RGBA{71, 85, 105}, 2.0);
  for (int b : o.boundary) bx.push_back(m.nodes[b].x), by.push_back(m.nodes[b].y);
  if (!bx.empty()) mesh.points(bx, by, "boundary nodes", g::class_color(1), 4.0);
  mesh.x_limits(xlo - 0.03 * sx, xhi + 0.03 * sx).y_limits(ylo - 0.03 * sy, yhi + (bx.empty() ? 0.03 : 0.2) * sy).title("Mesh").x_label("x").y_label("y");
  mesh.subtitle(std::format("{} nodes, {} triangles; angles {}° to {}°", m.nodes.size(), m.triangles.size(), g::format_value(amin, 1), g::format_value(amax, 1)));
  // Field panel.
  const auto [ulo, uhi] = std::ranges::minmax(u);
  const auto scale = g::ColorScale::sequential(ulo, uhi > ulo ? uhi : ulo + 1);
  auto field = g::RPlot::create();
  for (const auto& t : m.triangles) {
    const double mean = (u[t.a] + u[t.b] + u[t.c]) / 3;
    field.polygon({m.nodes[t.a].x, m.nodes[t.b].x, m.nodes[t.c].x}, {m.nodes[t.a].y, m.nodes[t.b].y, m.nodes[t.c].y}, scale(mean), true);
  }
  field.x_limits(xlo - 0.03 * sx, xhi + 0.03 * sx).y_limits(ylo - 0.03 * sy, yhi + 0.03 * sy);
  g::add_color_bar(field, scale, {.label = o.value_label});
  field.title(o.value_label).x_label("x").y_label("y").subtitle(std::format("{} from {} to {}", o.value_label, compact(ulo), compact(uhi)));
  auto layout = g::RLayout::create(1, o.exact ? 3 : 2);
  layout.add(mesh).add(field);
  if (o.exact) {
    const auto err = element_l2_errors(m, u, o.exact);
    double total = 0;
    for (double e : err) total += e * e;
    const auto worst = std::ranges::max_element(err) - err.begin();
    std::vector<double> le;
    for (double e : err) le.push_back(std::log10(std::max(e, 1e-16)));
    const auto [elo, ehi] = std::ranges::minmax(le);
    const auto es = g::ColorScale::sequential(elo, ehi > elo ? ehi : elo + 1);
    auto ep = g::RPlot::create();
    for (std::size_t k = 0; k < m.triangles.size(); ++k) {
      const auto& t = m.triangles[k];
      ep.polygon({m.nodes[t.a].x, m.nodes[t.b].x, m.nodes[t.c].x}, {m.nodes[t.a].y, m.nodes[t.b].y, m.nodes[t.c].y}, es(le[k]), true);
    }
    ep.x_limits(xlo - 0.03 * sx, xhi + 0.03 * sx).y_limits(ylo - 0.03 * sy, yhi + 0.03 * sy);
    g::add_color_bar(ep, es, {.label = "log10 error"});
    const auto& wt = m.triangles[worst];
    ep.title("L2 error by element").x_label("x").y_label("y");
    ep.subtitle(std::format("total {}; largest {} near ({}, {})", compact(std::sqrt(total)), compact(err[worst]),
                            compact((m.nodes[wt.a].x + m.nodes[wt.b].x + m.nodes[wt.c].x) / 3), compact((m.nodes[wt.a].y + m.nodes[wt.b].y + m.nodes[wt.c].y) / 3)));
    layout.add(ep);
  }
  layout.title(o.title).size(o.exact ? 1600 : 1100, 560).fit_panels();
  return layout;
}

}  // namespace datamunge::fem
