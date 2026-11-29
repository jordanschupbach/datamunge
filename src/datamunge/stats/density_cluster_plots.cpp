/// @file density_cluster_plots.cpp
/// @brief k-distance graphs and DBSCAN point roles.

#include <datamunge/stats/density_cluster_plots.hpp>

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/cluster_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

namespace {
double dist(const linalg::DenseMatrix<double>& X, std::size_t a, std::size_t b) {
  double s = 0;
  for (std::size_t j = 0; j < X.cols(); ++j) s += (X(a, j) - X(b, j)) * (X(a, j) - X(b, j));
  return std::sqrt(s);
}
} // namespace

std::vector<double> k_distances(const linalg::DenseMatrix<double>& X, std::size_t k) {
  const std::size_t n = X.rows();
  if (k < 1 || k >= n) throw std::invalid_argument("k_distances: k must be between 1 and rows - 1");
  std::vector<double> out(n), d(n - 1);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t q = 0;
    for (std::size_t j = 0; j < n; ++j)
      if (j != i) d[q++] = dist(X, i, j);
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k - 1), d.end());
    out[i] = d[k - 1];
  }
  return out;
}

graphics::RPlot plot_k_distance(const linalg::DenseMatrix<double>& X, std::size_t k, std::optional<double> eps) {
  if (X.rows() < 3) throw std::invalid_argument("plot_k_distance: need at least 3 rows");
  auto d = k_distances(X, k);
  std::ranges::sort(d);
  std::vector<double> rank(d.size());
  for (std::size_t i = 0; i < d.size(); ++i) rank[i] = static_cast<double>(i + 1);
  // The curve rises; the knee is the furthest point below the chord of the rising curve.
  const std::size_t knee = elbow_index(rank, d);
  const graphics::RGBA blue{37, 99, 235}, orange{234, 88, 12}, grey{100, 116, 139};
  auto plot = graphics::RPlot::create();
  plot.lines(rank, d, blue, 2.0).points({rank[knee]}, {d[knee]}, "knee", orange, 8.0);
  const std::string sub = std::format("knee at {} (rank {} of {})", graphics::format_value(d[knee], 4), knee + 1, d.size());
  if (eps) {
    const auto core = static_cast<std::size_t>(std::ranges::count_if(d, [&](double v) { return v <= *eps; }));
    plot.lines({rank.front(), rank.back()}, {*eps, *eps}, std::format("eps = {}: {} of {} core", graphics::format_value(*eps, 4), core, d.size()), grey, 1.4);
  }
  plot.title(std::format("Sorted {}-nearest-neighbour distances", k)).subtitle(sub).x_label("points, sorted").y_label(std::format("distance to neighbour {}", k));
  return plot;
}

std::vector<DensityPointType> dbscan_point_types(const linalg::DenseMatrix<double>& X, double eps, std::size_t min_samples) {
  if (!(eps > 0)) throw std::invalid_argument("dbscan_point_types: eps must be positive");
  if (min_samples == 0) throw std::invalid_argument("dbscan_point_types: min_samples must be at least 1");
  const std::size_t n = X.rows();
  std::vector<std::vector<std::size_t>> nb(n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (dist(X, i, j) <= eps) nb[i].push_back(j);  // includes i itself
  std::vector<DensityPointType> t(n, DensityPointType::Noise);
  for (std::size_t i = 0; i < n; ++i)
    if (nb[i].size() >= min_samples) t[i] = DensityPointType::Core;
  for (std::size_t i = 0; i < n; ++i)
    if (t[i] != DensityPointType::Core)
      for (auto j : nb[i])
        if (t[j] == DensityPointType::Core) { t[i] = DensityPointType::Border; break; }
  return t;
}

graphics::RPlot plot_dbscan_point_types(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                                        const std::vector<DensityPointType>& types, double eps, std::size_t min_samples,
                                        const std::string& x_label, const std::string& y_label) {
  const std::size_t n = x.size();
  if (n == 0 || y.size() != n || labels.size() != n || types.size() != n)
    throw std::invalid_argument("plot_dbscan_point_types: x, y, labels and types must be non-empty and the same size");
  const auto pal = graphics::class_palette();
  const graphics::RGBA grey{148, 163, 184}, ring{17, 24, 39};
  auto plot = graphics::RPlot::create();
  std::size_t core = 0, border = 0, noise = 0;
  int clusters = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (types[i] == DensityPointType::Noise && labels[i] >= 0) throw std::invalid_argument("plot_dbscan_point_types: a noise point has a cluster label");
    clusters = std::max(clusters, labels[i] + 1);
  }
  // eps circles around border and noise points.
  for (std::size_t i = 0; i < n; ++i) {
    if (types[i] == DensityPointType::Core) continue;
    std::vector<double> cx, cy;
    for (int s = 0; s <= 48; ++s) {
      const double a = 2 * std::numbers::pi * s / 48;
      cx.push_back(x[i] + eps * std::cos(a)), cy.push_back(y[i] + eps * std::sin(a));
    }
    plot.lines(cx, cy, types[i] == DensityPointType::Noise ? grey : graphics::tint(pal[static_cast<std::size_t>(labels[i]) % pal.size()], 0.4), 0.9);
  }
  for (int c = -1; c < clusters; ++c) {
    std::vector<double> cx, cy, bx, by;
    for (std::size_t i = 0; i < n; ++i) {
      if (labels[i] != c) continue;
      if (types[i] == DensityPointType::Core) cx.push_back(x[i]), cy.push_back(y[i]);
      else bx.push_back(x[i]), by.push_back(y[i]);
    }
    if (c < 0) {
      if (!bx.empty()) plot.points(bx, by, "noise", grey, 4.5);
      noise += bx.size();
      continue;
    }
    const auto col = pal[static_cast<std::size_t>(c) % pal.size()];
    if (!cx.empty()) plot.points(cx, cy, std::format("cluster {} core", c), col, 4.5);
    if (!bx.empty()) plot.points(bx, by, ring, 4.5).points(bx, by, std::format("cluster {} border", c), graphics::tint(col, 0.35), 3.0);
    core += cx.size(), border += bx.size();
  }
  plot.aspect(1.0).title("DBSCAN point roles")
      .subtitle(std::format("eps {}, min_samples {}: {} core, {} border, {} noise; {} cluster{}", graphics::format_value(eps, 3), min_samples, core, border, noise, clusters, clusters == 1 ? "" : "s"))
      .x_label(x_label).y_label(y_label);
  return plot;
}

graphics::RPlot plot_condensed_tree(const HdbscanFit& fit) {
  if (fit.clusters.empty()) throw std::invalid_argument("plot_condensed_tree: the fit has no clusters");
  const std::size_t n = fit.labels.size(), root = fit.clusters.front().id;
  // Largest finite density, for capping infinite ones.
  long double top = 0;
  for (const auto& e : fit.condensed_tree)
    if (std::isfinite(static_cast<double>(e.lambda))) top = std::max(top, e.lambda);
  for (const auto& c : fit.clusters)
    if (std::isfinite(static_cast<double>(c.birth_lambda))) top = std::max(top, c.birth_lambda);
  if (top <= 0) top = 1;
  const auto cap = [&](long double l) { return std::isfinite(static_cast<double>(l)) ? static_cast<double>(l) : 1.05 * static_cast<double>(top); };
  std::map<std::size_t, const HdbscanCluster*> by_id;
  for (const auto& c : fit.clusters) by_id[c.id] = &c;
  std::map<std::size_t, std::vector<const HdbscanCondensedEdge*>> out;
  for (const auto& e : fit.condensed_tree) out[e.parent].push_back(&e);
  // Slot widths: a cluster needs room for itself and for its children side by side.
  std::map<std::size_t, double> slot;
  std::function<double(std::size_t)> width = [&](std::size_t id) {
    double kids = 0;
    for (const auto* e : out[id])
      if (e->child >= n) kids += width(e->child);
    return slot[id] = std::max(static_cast<double>(by_id.at(id)->birth_size), kids + 0.0);
  };
  width(root);
  std::map<std::size_t, double> centre;
  std::function<void(std::size_t, double)> place = [&](std::size_t id, double left) {
    centre[id] = left + 0.5 * slot[id];
    double kids = 0;
    for (const auto* e : out[id])
      if (e->child >= n) kids += slot[e->child];
    double x = left + 0.5 * (slot[id] - kids);
    for (const auto* e : out[id])
      if (e->child >= n) place(e->child, x), x += slot[e->child];
  };
  place(root, 0.0);
  const auto pal = graphics::class_palette();
  const graphics::RGBA band{148, 163, 184}, line{51, 65, 85}, orange{234, 88, 12};
  auto plot = graphics::RPlot::create();
  std::size_t selected = 0, k = 0;
  std::string stabilities;
  for (const auto& c : fit.clusters) {
    // Remaining points against density: start at birth size, drop at every outgoing edge.
    std::vector<std::pair<double, double>> events;  // (lambda, points leaving)
    for (const auto* e : out[c.id]) events.push_back({cap(e->lambda), static_cast<double>(e->child_size)});
    std::ranges::sort(events);
    double remaining = static_cast<double>(c.birth_size), l = cap(c.birth_lambda);
    std::vector<double> lx, rx, ly;  // left and right edges at each step, y = -lambda
    lx.push_back(centre[c.id] - remaining / 2), rx.push_back(centre[c.id] + remaining / 2), ly.push_back(-l);
    for (const auto& [el, drop] : events) {
      lx.push_back(centre[c.id] - remaining / 2), rx.push_back(centre[c.id] + remaining / 2), ly.push_back(-el);
      remaining = std::max(0.0, remaining - drop);
      lx.push_back(centre[c.id] - remaining / 2), rx.push_back(centre[c.id] + remaining / 2), ly.push_back(-el);
      l = el;
    }
    std::vector<double> px(lx), py(ly);
    for (std::size_t i = rx.size(); i-- > 0;) px.push_back(rx[i]), py.push_back(ly[i]);
    const auto col = c.selected ? graphics::tint(pal[k % pal.size()], 0.35) : band;
    plot.polygon(px, py, col, true);
    if (c.selected) {
      plot.polygon(px, py, orange, false);
      plot.text(centre[c.id], -cap(c.birth_lambda) - 0.06 * static_cast<double>(top), graphics::format_value(static_cast<double>(c.stability), 3), line, 12.0);
      stabilities += (stabilities.empty() ? "" : ", ") + graphics::format_value(static_cast<double>(c.stability), 3);
      ++selected, ++k;
    }
    for (const auto* e : out[c.id])
      if (e->child >= n) plot.lines({centre[c.id], centre[e->child]}, {-cap(e->lambda), -cap(e->lambda)}, line, 1.2);
  }
  std::vector<double> ticks;
  std::vector<std::string> labels;
  const double raw = static_cast<double>(top) / 4, mag = std::pow(10.0, std::floor(std::log10(raw)));
  const double step = raw / mag <= 1 ? mag : raw / mag <= 2 ? 2 * mag : raw / mag <= 5 ? 5 * mag : 10 * mag;
  for (double v = 0; v <= 1.05 * static_cast<double>(top) + 1e-12; v += step) ticks.push_back(-v), labels.push_back(graphics::format_value(v, 4));
  plot.y_ticks(ticks, labels).x_ticks({0.0}, {""}).show_grid(false)
      .x_limits(-0.02 * slot[root], 1.02 * slot[root]).y_limits(-1.08 * static_cast<double>(top), 0.06 * static_cast<double>(top))
      .title("Condensed tree")
      .subtitle(std::format("{} of {} condensed clusters selected{}{}", selected, fit.clusters.size(), stabilities.empty() ? "" : "; stability ", stabilities))
      .x_label("points (band width)").y_label("density λ = 1 / distance");
  return plot;
}

MstReachability mst_reachability(const HdbscanFit& fit) {
  const std::size_t n = fit.labels.size();
  if (n == 0 || fit.minimum_spanning_tree.size() + 1 != n) throw std::invalid_argument("mst_reachability: the tree must span the points");
  std::vector<std::vector<std::pair<std::size_t, double>>> adj(n);
  for (const auto& e : fit.minimum_spanning_tree) adj[e.first].push_back({e.second, e.distance}), adj[e.second].push_back({e.first, e.distance});
  MstReachability r;
  std::vector<char> seen(n, 0);
  std::vector<double> best(n, std::numeric_limits<double>::infinity());
  best[0] = std::numeric_limits<double>::infinity();
  // Prim on the tree: n is small enough for an O(n^2) scan.
  std::size_t next = 0;
  for (std::size_t step = 0; step < n; ++step) {
    if (step > 0) {
      next = n;
      for (std::size_t i = 0; i < n; ++i)
        if (!seen[i] && std::isfinite(best[i]) && (next == n || best[i] < best[next] || (best[i] == best[next] && i < next))) next = i;
      if (next == n) throw std::invalid_argument("mst_reachability: the tree must span the points");
    }
    seen[next] = 1;
    r.order.push_back(next), r.distance.push_back(step == 0 ? std::numeric_limits<double>::infinity() : best[next]);
    for (const auto& [j, w] : adj[next])
      if (!seen[j]) best[j] = std::min(best[j], w);
  }
  return r;
}

graphics::RPlot plot_mst_reachability(const HdbscanFit& fit) {
  const auto r = mst_reachability(fit);
  double tallest = 0;
  for (double d : r.distance)
    if (std::isfinite(d)) tallest = std::max(tallest, d);
  const auto pal = graphics::class_palette();
  const graphics::RGBA grey{148, 163, 184};
  auto plot = graphics::RPlot::create();
  std::int64_t clusters = 0;
  for (auto l : fit.labels) clusters = std::max(clusters, l + 1);
  std::size_t noise = 0;
  // The walk's first point has no incoming edge: draw it as a pale full-height bar.
  plot.bars({0.0}, {tallest}, "walk start", graphics::RGBA{226, 232, 240}, 0.85);
  for (std::int64_t g = -1; g < clusters; ++g) {
    std::vector<double> pos, h;
    for (std::size_t q = 1; q < r.order.size(); ++q)
      if (fit.labels[r.order[q]] == g) pos.push_back(static_cast<double>(q)), h.push_back(r.distance[q]);
    if (g < 0) noise = pos.size() + (fit.labels[r.order[0]] < 0 ? 1 : 0);
    if (!pos.empty()) plot.bars(pos, h, g < 0 ? "noise" : std::format("cluster {}", g), g < 0 ? grey : pal[static_cast<std::size_t>(g) % pal.size()], 0.85);
  }
  plot.y_limits(0, 1.35 * tallest).title("Reachability along the spanning tree")
      .subtitle(std::format("{} cluster{}, {} noise; tallest bar {}", clusters, clusters == 1 ? "" : "s", noise, graphics::format_value(tallest, 4)))
      .x_label("points in spanning-tree walk order").y_label("mutual-reachability distance");
  return plot;
}

} // namespace datamunge::stats
