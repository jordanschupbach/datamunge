/// @file graph_predictions.cpp
/// @brief Graph with node predictions and edge weights.

#include <datamunge/plot/graph_predictions.hpp>

#include <datamunge/plot/graph_charts.hpp>
#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::graphics {

RPlot plot_graph_predictions(const std::vector<GraphNode>& nodes, const std::vector<GraphEdge>& edges, const GraphPredictionOptions& o) {
  const std::size_t n = nodes.size();
  if (n == 0) throw std::invalid_argument("plot_graph_predictions: no nodes");
  if (!o.positions.empty() && o.positions.size() != n) throw std::invalid_argument("plot_graph_predictions: one position per node");
  double wmax = 0;
  for (const auto& e : edges) {
    if (e.from >= n || e.to >= n) throw std::invalid_argument("plot_graph_predictions: edge to a missing node");
    if (!(e.weight >= 0) || !std::isfinite(e.weight)) throw std::invalid_argument("plot_graph_predictions: weights must be finite and non-negative");
    if (e.weight >= o.min_weight) wmax = std::max(wmax, e.weight);
  }
  auto pos = o.positions;
  if (pos.empty()) {
    std::vector<std::vector<double>> adj(n, std::vector<double>(n, 0));
    for (const auto& e : edges)
      if (e.from != e.to) adj[e.from][e.to] = adj[e.to][e.from] = std::max({adj[e.from][e.to], e.weight, 1e-6});
    pos = network_layout(adj, NetworkLayout::force, o.seed);
  }
  double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
  for (const auto& p : pos) x0 = std::min(x0, p[0]), x1 = std::max(x1, p[0]), y0 = std::min(y0, p[1]), y1 = std::max(y1, p[1]);
  const double span = std::max({x1 - x0, y1 - y0, 1e-9}), r = 0.07 * span;
  auto plot = RPlot::create();
  const std::vector<RGBA> palette{{37, 99, 235}, {234, 88, 12}, {22, 163, 74}, {147, 51, 234}, {219, 39, 119}, {13, 148, 136}};
  std::size_t drawn = 0;
  for (const auto& e : edges) {
    if (e.weight < o.min_weight) continue;
    ++drawn;
    const double w = wmax > 0 ? 0.6 + (o.max_edge_width - 0.6) * e.weight / wmax : 0.6;
    const RGBA ink{71, 85, 105, 0.35 + 0.55 * (wmax > 0 ? e.weight / wmax : 0)};
    const auto& a = pos[e.from];
    if (e.from == e.to) {
      // Self-loop: a ring above the node, its weight beside it.
      std::vector<double> lx, ly;
      for (int k = 0; k <= 40; ++k) {
        const double t = 2 * std::numbers::pi * k / 40;
        lx.push_back(a[0] + 0.6 * r * std::cos(t)), ly.push_back(a[1] + 1.55 * r + 0.6 * r * std::sin(t));
      }
      plot.lines(lx, ly, "", ink, w);
      plot.text(a[0] + 1.45 * r, a[1] + 1.9 * r, format_value(e.weight, 2), RGBA{30, 41, 59}, 11);
      continue;
    }
    const auto& b = pos[e.to];
    const double dx = b[0] - a[0], dy = b[1] - a[1], len = std::hypot(dx, dy);
    if (len <= 2.2 * r) continue;
    const double ux = dx / len, uy = dy / len;
    // Offset sideways when the reverse edge is drawn too.
    const bool reverse = std::any_of(edges.begin(), edges.end(), [&](const GraphEdge& f) { return f.from == e.to && f.to == e.from && f.weight >= o.min_weight; });
    const double off = reverse ? 0.28 * r : 0.0, px = -uy * off, py = ux * off;
    const double sx = a[0] + ux * 1.15 * r + px, sy = a[1] + uy * 1.15 * r + py;
    const double ex = b[0] - ux * 1.25 * r + px, ey = b[1] - uy * 1.25 * r + py;
    plot.arrows({sx}, {sy}, {ex - sx}, {ey - sy}, std::min(0.3, 1.6 * r / len), ink, w);
    // Label two fifths of the way from sender to receiver, pushed to the left of the arrow (the side
    // a reciprocal edge is offset to), so the labels of a reciprocal pair do not collide.
    const double lx = sx + 0.4 * (ex - sx) - uy * 0.07 * span, ly = sy + 0.4 * (ey - sy) + ux * 0.07 * span;
    plot.text(lx, ly, format_value(e.weight, 2), RGBA{30, 41, 59}, 11);
  }
  std::size_t labelled = 0, right = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& v = nodes[i];
    const bool has = v.predicted >= 0;
    const RGBA fill = has ? palette[static_cast<std::size_t>(v.predicted) % palette.size()] : RGBA{203, 213, 225};
    const bool wrong = has && v.truth >= 0 && v.truth != v.predicted;
    if (v.truth >= 0 && has) ++labelled, right += !wrong;
    if (wrong) plot.points({pos[i][0]}, {pos[i][1]}, "", RGBA{220, 38, 38}, 30);
    plot.points({pos[i][0]}, {pos[i][1]}, "", fill, 22);
    const auto cname = [&](int c) { return c >= 0 && static_cast<std::size_t>(c) < o.class_names.size() ? o.class_names[static_cast<std::size_t>(c)] : std::to_string(c); };
    std::string cap = v.label;
    if (has) cap += std::format(": {}{}", cname(v.predicted), std::isnan(v.probability) ? "" : std::format(" ({:.2f})", v.probability));
    if (wrong) cap += std::format(" (true {})", cname(v.truth));
    plot.text(pos[i][0], pos[i][1] - 2.6 * r, cap, wrong ? RGBA{185, 28, 28} : RGBA{30, 41, 59}, 12);
  }
  plot.x_limits(x0 - 0.35 * span, x1 + 0.35 * span).y_limits(y0 - 0.3 * span, y1 + 0.35 * span).hide_axes();
  plot.title(o.title).subtitle(std::format("{} of {} labelled nodes right; {} edge{} with weight ≥ {}", right, labelled, drawn, drawn == 1 ? "" : "s",
                                           format_value(o.min_weight, 3)));
  return plot;
}

} // namespace datamunge::graphics
