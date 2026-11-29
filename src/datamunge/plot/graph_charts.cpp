/// @file graph_charts.cpp
/// @brief Dendrograms, network layouts, Sankey/alluvial diagrams, UpSet and correlation plots.

#include <datamunge/plot/graph_charts.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>

namespace datamunge::graphics {
namespace {

/// @brief Default categorical colours for clusters, flows and nodes.
/// @return Eight distinguishable colours.
const std::vector<RGBA>& categorical() {
  static const std::vector<RGBA> p{{37, 99, 235}, {234, 88, 12}, {22, 163, 74}, {147, 51, 234},
                                   {220, 38, 38}, {8, 145, 178}, {202, 138, 4}, {219, 39, 119}};
  return p;
}

/// @brief Children of every internal node and the root id; validates that merges form one tree.
/// @param merges n − 1 merges.
/// @return Pair of (children per id, root id).
/// @throws std::invalid_argument If an id is out of range or used twice.
std::pair<std::vector<std::array<std::size_t, 2>>, std::size_t> tree_children(const std::vector<DendrogramMerge>& merges) {
  const std::size_t n = merges.size() + 1;
  std::vector<std::array<std::size_t, 2>> kids(2 * n - 1, {SIZE_MAX, SIZE_MAX});
  std::vector<bool> used(2 * n - 1, false);
  for (std::size_t k = 0; k < merges.size(); ++k) {
    const auto a = merges[k].left, b = merges[k].right;
    if (a >= n + k || b >= n + k || a == b || used[a] || used[b])
      throw std::invalid_argument("dendrogram: merges do not form a binary tree in merge order");
    used[a] = used[b] = true;
    kids[n + k] = {a, b};
  }
  return {kids, 2 * n - 2};
}

/// @brief Approximate data units per pixel along x for a plot of the given x span.
/// @param plot Plot (for its width).
/// @param span Data span along x.
/// @return Data units per pixel.
double units_per_px(const Plot& plot, double span) {
  return span / std::max(100.0, static_cast<double>(plot.width()) - 114.0);
}

} // namespace

std::vector<DendrogramMerge> average_linkage(const std::vector<std::vector<double>>& distances) {
  const std::size_t n = distances.size();
  for (const auto& r : distances)
    if (r.size() != n) throw std::invalid_argument("average_linkage: distance matrix must be square");
  std::vector<std::size_t>         id(n), size(n, 1);
  std::vector<bool>                alive(n, true);
  std::vector<std::vector<double>> d = distances;
  std::iota(id.begin(), id.end(), 0);
  std::vector<DendrogramMerge> out;
  for (std::size_t step = 0; step + 1 < n; ++step) {
    double      best = std::numeric_limits<double>::infinity();
    std::size_t bi = 0, bj = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!alive[i]) continue;
      for (std::size_t j = i + 1; j < n; ++j) {
        if (!alive[j]) continue;
        const bool better = d[i][j] < best - 1e-15 ||
                            (std::abs(d[i][j] - best) <= 1e-15 && std::min(id[i], id[j]) < std::min(id[bi], id[bj]));
        if (better) best = d[i][j], bi = i, bj = j;
      }
    }
    out.push_back({std::min(id[bi], id[bj]), std::max(id[bi], id[bj]), best});
    for (std::size_t k = 0; k < n; ++k) {
      if (!alive[k] || k == bi || k == bj) continue;
      const double v = (d[bi][k] * static_cast<double>(size[bi]) + d[bj][k] * static_cast<double>(size[bj])) /
                       static_cast<double>(size[bi] + size[bj]);
      d[bi][k] = d[k][bi] = v;
    }
    size[bi] += size[bj];
    alive[bj] = false;
    id[bi]    = n + step;
  }
  return out;
}

std::vector<std::size_t> dendrogram_order(const std::vector<DendrogramMerge>& merges) {
  const auto [kids, root] = tree_children(merges);
  const std::size_t        n = merges.size() + 1;
  std::vector<std::size_t> order, stack{root};
  while (!stack.empty()) {
    const auto v = stack.back();
    stack.pop_back();
    if (v < n) {
      order.push_back(v);
      continue;
    }
    stack.push_back(kids[v][1]);
    stack.push_back(kids[v][0]);
  }
  return order;
}

std::vector<std::size_t> cut_dendrogram(const std::vector<DendrogramMerge>& merges, double height) {
  const std::size_t n = merges.size() + 1;
  tree_children(merges);
  std::vector<std::size_t> parent(2 * n - 1);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](std::size_t v) {
    while (parent[v] != v) v = parent[v] = parent[parent[v]];
    return v;
  };
  for (std::size_t k = 0; k < merges.size(); ++k) {
    if (merges[k].height <= height) parent[find(merges[k].left)] = parent[find(merges[k].right)] = n + k;
  }
  std::map<std::size_t, std::size_t> number;
  std::vector<std::size_t>           out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto r = find(i);
    const auto it = number.try_emplace(r, number.size()).first;
    out[i]        = it->second;
  }
  return out;
}

RPlot dendrogram(const std::vector<DendrogramMerge>& merges, const DendrogramOptions& options) {
  if (merges.empty()) throw std::invalid_argument("dendrogram: need at least two leaves");
  const std::size_t n = merges.size() + 1;
  if (!options.labels.empty() && options.labels.size() != n) throw std::invalid_argument("dendrogram: one label per leaf");
  const auto [kids, root] = tree_children(merges);
  const auto order        = dendrogram_order(merges);
  std::vector<double> pos(2 * n - 1, 0.0), h(2 * n - 1, 0.0);
  for (std::size_t r = 0; r < n; ++r) pos[order[r]] = static_cast<double>(r);
  for (std::size_t k = 0; k < merges.size(); ++k) {
    pos[n + k] = 0.5 * (pos[merges[k].left] + pos[merges[k].right]);
    h[n + k]   = merges[k].height;
  }
  const bool cut      = !std::isnan(options.cut_height);
  const auto clusters = cut ? cut_dendrogram(merges, options.cut_height) : std::vector<std::size_t>(n, 0);
  // Cluster of each node when its whole subtree lies below the cut; SIZE_MAX otherwise.
  std::vector<std::size_t> node_cluster(2 * n - 1, SIZE_MAX);
  for (std::size_t i = 0; i < n; ++i) node_cluster[i] = cut ? clusters[i] : SIZE_MAX;
  for (std::size_t k = 0; k < merges.size(); ++k) {
    const auto a = node_cluster[merges[k].left], b = node_cluster[merges[k].right];
    node_cluster[n + k] = (cut && a == b && merges[k].height <= options.cut_height) ? a : SIZE_MAX;
  }
  const auto& pal = options.palette.empty() ? categorical() : options.palette;
  // One segment layer per colour.
  std::map<std::size_t, std::array<std::vector<double>, 4>> layers;
  auto seg = [&](std::size_t colour, double p0, double h0, double p1, double h1) {
    auto& L = layers[colour];
    if (options.horizontal) std::swap(p0, h0), std::swap(p1, h1);
    L[0].push_back(p0), L[1].push_back(h0), L[2].push_back(p1), L[3].push_back(h1);
  };
  for (std::size_t k = 0; k < merges.size(); ++k) {
    const std::size_t v = n + k, a = merges[k].left, b = merges[k].right;
    const auto colour   = node_cluster[v];
    seg(colour == SIZE_MAX ? node_cluster[a] : colour, pos[a], h[a], pos[a], h[v]);
    seg(colour == SIZE_MAX ? node_cluster[b] : colour, pos[b], h[b], pos[b], h[v]);
    seg(colour, pos[a], h[v], pos[b], h[v]);
  }
  auto plot = RPlot::create();
  plot.title("").show_grid(false);
  for (auto& [colour, L] : layers) {
    const RGBA c = colour == SIZE_MAX ? options.color : pal[colour % pal.size()];
    plot.segments(L[0], L[1], L[2], L[3], c, 1.5);
  }
  std::vector<double>      ticks(n);
  std::vector<std::string> names(n);
  for (std::size_t r = 0; r < n; ++r) {
    ticks[r] = static_cast<double>(r);
    names[r] = options.labels.empty() ? std::to_string(order[r] + 1) : options.labels[order[r]];
  }
  const double top = h[root] > 0 ? h[root] : 1.0;
  if (options.horizontal) {
    plot.y_ticks(ticks, names).x_label("height").y_label("");
    plot.y_limits(-0.6, static_cast<double>(n) - 0.4).x_limits(0, top * 1.05);
    if (cut) plot.abline_v(options.cut_height, RGBA{220, 38, 38}, 1.2);
  } else {
    plot.x_ticks(ticks, names).y_label("height").x_label("");
    plot.x_limits(-0.6, static_cast<double>(n) - 0.4).y_limits(0, top * 1.05);
    if (cut) plot.abline_h(options.cut_height, RGBA{220, 38, 38}, 1.2);
  }
  return plot;
}

std::vector<std::array<double, 2>> network_layout(const std::vector<std::vector<double>>& adjacency, NetworkLayout layout,
                                                  unsigned seed, std::size_t iterations) {
  const std::size_t n = adjacency.size();
  for (const auto& r : adjacency)
    if (r.size() != n) throw std::invalid_argument("network_layout: adjacency must be square");
  std::vector<std::array<double, 2>> p(n, {0.0, 0.0});
  if (n == 0) return p;
  if (layout == NetworkLayout::circular) {
    for (std::size_t i = 0; i < n; ++i) {
      const double t = 2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n);
      p[i]           = {std::cos(t), std::abs(std::sin(t)) < 1e-12 ? 0.0 : std::sin(t)};
    }
    return p;
  }
  if (layout == NetworkLayout::layered) {
    std::vector<std::size_t> indeg(n, 0), layer(n, 0), queue;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        if (i != j && adjacency[i][j] != 0) ++indeg[j];
    for (std::size_t i = 0; i < n; ++i)
      if (!indeg[i]) queue.push_back(i);
    std::size_t seen = 0;
    while (seen < queue.size()) {
      const auto v = queue[seen++];
      for (std::size_t j = 0; j < n; ++j) {
        if (j == v || adjacency[v][j] == 0) continue;
        layer[j] = std::max(layer[j], layer[v] + 1);
        if (--indeg[j] == 0) queue.push_back(j);
      }
    }
    if (seen != n) throw std::invalid_argument("network_layout: layered layout needs an acyclic graph");
    const std::size_t L = *std::ranges::max_element(layer) + 1;
    std::vector<std::vector<std::size_t>> rows(L);
    for (std::size_t i = 0; i < n; ++i) rows[layer[i]].push_back(i);
    std::vector<double> rank(n);
    auto place = [&] {
      for (auto& r : rows)
        for (std::size_t k = 0; k < r.size(); ++k) rank[r[k]] = static_cast<double>(k) - 0.5 * static_cast<double>(r.size() - 1);
    };
    place();
    for (int sweep = 0; sweep < 6; ++sweep) {
      const bool down = sweep % 2 == 0;
      for (std::size_t li = 1; li < L; ++li) {
        const std::size_t l = down ? li : L - 1 - li;
        std::vector<std::pair<double, std::size_t>> key;
        for (const auto v : rows[l]) {
          double s = 0, c = 0;
          for (std::size_t u = 0; u < n; ++u) {
            const bool linked = down ? adjacency[u][v] != 0 : adjacency[v][u] != 0;
            if (linked && u != v) s += rank[u], c += 1;
          }
          key.push_back({c > 0 ? s / c : rank[v], v});
        }
        std::ranges::stable_sort(key, {}, &std::pair<double, std::size_t>::first);
        for (std::size_t k = 0; k < key.size(); ++k) rows[l][k] = key[k].second;
        place();
      }
    }
    for (std::size_t i = 0; i < n; ++i) p[i] = {static_cast<double>(layer[i]), -rank[i]};
    return p;
  }
  // Fruchterman–Reingold on the symmetrized absolute weights.
  std::mt19937                           gen(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (auto& q : p) q = {u(gen), u(gen)};
  double wmax = 0;
  for (const auto& r : adjacency)
    for (double w : r) wmax = std::max(wmax, std::abs(w));
  const double k = std::sqrt(4.0 / static_cast<double>(n));
  for (std::size_t it = 0; it < iterations; ++it) {
    const double temp = 0.2 * (1.0 - static_cast<double>(it) / static_cast<double>(iterations)) + 1e-3;
    std::vector<std::array<double, 2>> disp(n, {0.0, 0.0});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        double dx = p[i][0] - p[j][0], dy = p[i][1] - p[j][1];
        double d  = std::hypot(dx, dy);
        if (d < 1e-9) dx = 1e-3 * (static_cast<double>(i) - static_cast<double>(j)), dy = 1e-3, d = std::hypot(dx, dy);
        double f = k * k / d;
        const double w = std::max(std::abs(adjacency[i][j]), std::abs(adjacency[j][i]));
        if (w > 0 && wmax > 0) f -= d * d / k * (w / wmax);
        disp[i][0] += dx / d * f, disp[i][1] += dy / d * f;
        disp[j][0] -= dx / d * f, disp[j][1] -= dy / d * f;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      const double len = std::hypot(disp[i][0], disp[i][1]);
      if (len > 0) {
        const double step = std::min(len, temp);
        p[i][0] += disp[i][0] / len * step, p[i][1] += disp[i][1] / len * step;
      }
      p[i][0] = std::clamp(p[i][0], -3.0, 3.0), p[i][1] = std::clamp(p[i][1], -3.0, 3.0);
    }
  }
  double cx = 0, cy = 0, r = 0;
  for (const auto& q : p) cx += q[0] / static_cast<double>(n), cy += q[1] / static_cast<double>(n);
  for (const auto& q : p) r = std::max({r, std::abs(q[0] - cx), std::abs(q[1] - cy)});
  for (auto& q : p) q = {r > 0 ? (q[0] - cx) / r : 0.0, r > 0 ? (q[1] - cy) / r : 0.0};
  return p;
}

RPlot network_plot(const std::vector<std::vector<double>>& adjacency, const NetworkOptions& options) {
  const auto        pos = network_layout(adjacency, options.layout, options.seed);
  const std::size_t n   = pos.size();
  if (!options.labels.empty() && options.labels.size() != n) throw std::invalid_argument("network_plot: one label per node");
  if (!options.node_colors.empty() && options.node_colors.size() != n)
    throw std::invalid_argument("network_plot: one colour per node");
  double wmax = 0;
  for (const auto& r : adjacency)
    for (double w : r) wmax = std::max(wmax, std::abs(w));
  auto plot = RPlot::create();
  plot.title("").hide_axes(true).show_grid(false);
  double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
  for (const auto& q : pos) x0 = std::min(x0, q[0]), x1 = std::max(x1, q[0]), y0 = std::min(y0, q[1]), y1 = std::max(y1, q[1]);
  const double span = std::max({x1 - x0, y1 - y0, 1.0});
  const double node_r = 0.04 * span;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = options.directed ? 0 : i + 1; j < n; ++j) {
      const double w = adjacency[i][j] != 0 || options.directed ? adjacency[i][j] : adjacency[j][i];
      if (i == j || w == 0) continue;
      const RGBA c = !options.signed_colors ? RGBA{100, 116, 139, 0.8} : w > 0 ? RGBA{37, 99, 235, 0.75} : RGBA{220, 38, 38, 0.75};
      const double width = 0.6 + (options.max_edge_width - 0.6) * std::abs(w) / (wmax > 0 ? wmax : 1.0);
      if (options.directed) {
        const double dx = pos[j][0] - pos[i][0], dy = pos[j][1] - pos[i][1], d = std::hypot(dx, dy);
        if (d <= 2 * node_r) continue;
        const double sx = pos[i][0] + dx / d * node_r, sy = pos[i][1] + dy / d * node_r;
        const double ex = dx * (1 - 2 * node_r / d), ey = dy * (1 - 2 * node_r / d);
        plot.arrows({sx}, {sy}, {ex}, {ey}, std::min(1.0, 0.08 * span / std::hypot(ex, ey)), c, width);
      } else {
        plot.segments({pos[i][0]}, {pos[i][1]}, {pos[j][0]}, {pos[j][1]}, c, width);
      }
    }
  }
  std::vector<double> px, py;
  std::vector<RGBA>   pc;
  for (std::size_t i = 0; i < n; ++i) {
    px.push_back(pos[i][0]), py.push_back(pos[i][1]);
    pc.push_back(options.node_colors.empty() ? RGBA{241, 245, 249} : options.node_colors[i]);
  }
  plot.points_colored(px, py, pc, 9.0);
  for (std::size_t i = 0; i < n; ++i) {
    plot.text(pos[i][0], pos[i][1] + 0.08 * span, options.labels.empty() ? std::to_string(i + 1) : options.labels[i],
              RGBA{17, 24, 39}, 12.0);
  }
  plot.x_limits(x0 - 0.15 * span, x1 + 0.15 * span).y_limits(y0 - 0.12 * span, y1 + 0.18 * span);
  return plot;
}

RPlot sankey(const std::vector<std::vector<std::string>>& stage_nodes, const std::vector<SankeyFlow>& flows,
             const std::vector<RGBA>& palette) {
  const std::size_t S = stage_nodes.size();
  if (S < 2) throw std::invalid_argument("sankey: need at least two stages");
  std::vector<std::vector<double>> in(S), out(S);
  for (std::size_t s = 0; s < S; ++s) in[s].assign(stage_nodes[s].size(), 0.0), out[s].assign(stage_nodes[s].size(), 0.0);
  for (const auto& f : flows) {
    if (f.stage + 1 >= S || f.from >= stage_nodes[f.stage].size() || f.to >= stage_nodes[f.stage + 1].size())
      throw std::invalid_argument("sankey: flow refers to a missing stage or node");
    if (!(f.value >= 0)) throw std::invalid_argument("sankey: flow values must be nonnegative");
    out[f.stage][f.from] += f.value;
    in[f.stage + 1][f.to] += f.value;
  }
  const double gap = 0.03;
  double       scale = std::numeric_limits<double>::infinity();
  std::vector<std::vector<double>> size(S);
  for (std::size_t s = 0; s < S; ++s) {
    double total = 0;
    for (std::size_t k = 0; k < stage_nodes[s].size(); ++k) {
      size[s].push_back(std::max(in[s][k], out[s][k]));
      total += size[s].back();
    }
    const double room = 1.0 - gap * static_cast<double>(stage_nodes[s].size() > 0 ? stage_nodes[s].size() - 1 : 0);
    if (total > 0) scale = std::min(scale, room / total);
  }
  if (!std::isfinite(scale)) scale = 1.0;
  // Node tops, stacked from y = 1 downwards and centred vertically in each column.
  std::vector<std::vector<double>> top(S);
  for (std::size_t s = 0; s < S; ++s) {
    double used = 0;
    for (double v : size[s]) used += v * scale;
    used += gap * static_cast<double>(size[s].size() > 0 ? size[s].size() - 1 : 0);
    double y = 0.5 + used / 2;
    for (double v : size[s]) top[s].push_back(y), y -= v * scale + gap;
  }
  const auto& pal = palette.empty() ? categorical() : palette;
  const double w  = 0.06;
  auto plot = RPlot::create();
  plot.title("").hide_axes(true).show_grid(false);
  // Flows: offsets within source (by target) and target (by source).
  auto sorted = flows;
  std::ranges::stable_sort(sorted, [](const SankeyFlow& a, const SankeyFlow& b) {
    return std::tie(a.stage, a.from, a.to) < std::tie(b.stage, b.from, b.to);
  });
  std::vector<std::vector<double>> out_off(S), in_off(S);
  for (std::size_t s = 0; s < S; ++s) out_off[s].assign(stage_nodes[s].size(), 0.0), in_off[s].assign(stage_nodes[s].size(), 0.0);
  std::vector<double> in_start(sorted.size());
  {
    auto by_target = sorted;
    std::vector<std::size_t> idx(sorted.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::ranges::stable_sort(idx, [&](std::size_t a, std::size_t b) {
      return std::tie(sorted[a].stage, sorted[a].to, sorted[a].from) < std::tie(sorted[b].stage, sorted[b].to, sorted[b].from);
    });
    for (const auto i : idx) {
      const auto& f = sorted[i];
      in_start[i]   = in_off[f.stage + 1][f.to];
      in_off[f.stage + 1][f.to] += f.value * scale;
    }
  }
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const auto& f  = sorted[i];
    const double h = f.value * scale;
    if (h <= 0) continue;
    const double a_top = top[f.stage][f.from] - out_off[f.stage][f.from];
    const double b_top = top[f.stage + 1][f.to] - in_start[i];
    out_off[f.stage][f.from] += h;
    const double xa = static_cast<double>(f.stage) + w, xb = static_cast<double>(f.stage + 1);
    std::vector<double> px, py;
    constexpr int m = 24;
    for (int t = 0; t <= m; ++t) {
      const double u = static_cast<double>(t) / m, s = u * u * (3 - 2 * u);
      px.push_back(xa + (xb - xa) * u), py.push_back(a_top + (b_top - a_top) * s);
    }
    for (int t = m; t >= 0; --t) {
      const double u = static_cast<double>(t) / m, s = u * u * (3 - 2 * u);
      px.push_back(xa + (xb - xa) * u), py.push_back(a_top - h + (b_top - a_top) * s);
    }
    const RGBA c = pal[(f.group == SIZE_MAX ? f.from : f.group) % pal.size()];
    plot.polygon(px, py, RGBA{c.r, c.g, c.b, 0.35}, true);
  }
  const double upx = units_per_px(plot, static_cast<double>(S - 1) + 0.5);
  for (std::size_t s = 0; s < S; ++s) {
    for (std::size_t k = 0; k < stage_nodes[s].size(); ++k) {
      const double x = static_cast<double>(s), t = top[s][k], b = t - size[s][k] * scale;
      if (size[s][k] <= 0) continue;
      const bool grouped = s > 0 && std::ranges::any_of(flows, [](const SankeyFlow& f) { return f.group != SIZE_MAX; });
      plot.polygon({x, x + w, x + w, x}, {b, b, t, t}, grouped ? RGBA{100, 116, 139} : pal[k % pal.size()], true);
      const auto&  label = stage_nodes[s][k];
      const double half  = 0.3 * 12.0 * static_cast<double>(label.size()) * upx;
      const double lx    = s + 1 == S ? x - 0.01 - half : x + w + 0.01 + half;
      plot.text(lx, 0.5 * (t + b), label, RGBA{17, 24, 39}, 12.0);
    }
  }
  plot.x_limits(-0.25, static_cast<double>(S - 1) + 0.25).y_limits(-0.02, 1.05);
  return plot;
}

RPlot alluvial(const std::vector<std::vector<std::string>>& assignments, const std::vector<std::string>& stage_titles) {
  if (assignments.size() < 2) throw std::invalid_argument("alluvial: need at least two stages");
  const std::size_t n = assignments[0].size();
  for (const auto& a : assignments)
    if (a.size() != n) throw std::invalid_argument("alluvial: every stage needs one label per item");
  std::vector<std::vector<std::string>> nodes(assignments.size());
  std::vector<std::vector<std::size_t>> index(assignments.size(), std::vector<std::size_t>(n));
  for (std::size_t s = 0; s < assignments.size(); ++s) {
    auto levels = assignments[s];
    std::ranges::sort(levels);
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    nodes[s] = levels;
    for (std::size_t i = 0; i < n; ++i)
      index[s][i] = static_cast<std::size_t>(std::ranges::lower_bound(levels, assignments[s][i]) - levels.begin());
  }
  std::map<std::array<std::size_t, 4>, double> counts;
  for (std::size_t s = 0; s + 1 < assignments.size(); ++s)
    for (std::size_t i = 0; i < n; ++i) counts[{s, index[s][i], index[s + 1][i], index[0][i]}] += 1;
  std::vector<SankeyFlow> flows;
  for (const auto& [k, v] : counts) flows.push_back({k[0], k[1], k[2], v, k[3]});
  auto plot = sankey(nodes, flows);
  if (!stage_titles.empty()) {
    for (std::size_t s = 0; s < std::min(stage_titles.size(), assignments.size()); ++s)
      plot.text(static_cast<double>(s) + 0.03, 1.03, stage_titles[s], RGBA{55, 65, 81}, 13.0);
  }
  return plot;
}

std::vector<UpsetIntersection> upset_intersections(const std::vector<std::vector<bool>>& membership) {
  std::vector<UpsetIntersection> out;
  if (membership.empty()) return out;
  const std::size_t k = membership[0].size();
  for (const auto& row : membership) {
    if (row.size() != k) throw std::invalid_argument("upset_intersections: rows differ in length");
    if (std::ranges::none_of(row, [](bool b) { return b; })) continue;
    auto it = std::ranges::find_if(out, [&](const UpsetIntersection& u) { return u.members == row; });
    if (it == out.end()) out.push_back({row, 1});
    else ++it->count;
  }
  std::ranges::stable_sort(out, std::greater<>{}, &UpsetIntersection::count);
  return out;
}

RPlot upset_plot(const std::vector<std::vector<bool>>& membership, const std::vector<std::string>& set_names,
                 std::size_t max_intersections) {
  auto inter = upset_intersections(membership);
  const std::size_t k = set_names.size();
  if (!membership.empty() && membership[0].size() != k) throw std::invalid_argument("upset_plot: one name per set");
  if (max_intersections && inter.size() > max_intersections) inter.resize(max_intersections);
  std::vector<std::size_t> set_size(k, 0);
  for (const auto& row : membership)
    for (std::size_t s = 0; s < k; ++s) set_size[s] += row[s];
  auto plot = RPlot::create();
  plot.title("").hide_axes(true).show_grid(false);
  const double H = 3.0, row_h = 0.7;
  std::size_t  cmax = 1, smax = 1;
  for (const auto& u : inter) cmax = std::max(cmax, u.count);
  for (auto s : set_size) smax = std::max(smax, s);
  const RGBA ink{31, 41, 55}, faint{209, 213, 219};
  for (std::size_t j = 0; j < inter.size(); ++j) {
    const double x = static_cast<double>(j), h = H * static_cast<double>(inter[j].count) / static_cast<double>(cmax);
    plot.polygon({x - 0.35, x + 0.35, x + 0.35, x - 0.35}, {0.3, 0.3, 0.3 + h, 0.3 + h}, ink, true);
    plot.text(x, 0.3 + h + 0.18, std::to_string(inter[j].count), ink, 11.0);
    double lo = 1e300, hi = -1e300;
    std::vector<double> mx, my, ox, oy;
    for (std::size_t s = 0; s < k; ++s) {
      const double y = -0.4 - static_cast<double>(s) * row_h;
      (inter[j].members[s] ? mx : ox).push_back(x);
      (inter[j].members[s] ? my : oy).push_back(y);
      if (inter[j].members[s]) lo = std::min(lo, y), hi = std::max(hi, y);
    }
    if (!ox.empty()) plot.points(ox, oy, faint, 6.0);
    if (hi > lo) plot.segments({x}, {lo}, {x}, {hi}, ink, 2.5);
    plot.points(mx, my, ink, 6.0);
  }
  const double right = -0.8, len = 2.6;
  for (std::size_t s = 0; s < k; ++s) {
    const double y = -0.4 - static_cast<double>(s) * row_h;
    const double l = len * static_cast<double>(set_size[s]) / static_cast<double>(smax);
    plot.polygon({right - 1.6 - l, right - 1.6, right - 1.6, right - 1.6 - l}, {y - 0.22, y - 0.22, y + 0.22, y + 0.22},
                 RGBA{100, 116, 139}, true);
    plot.text(right - 1.6 - l - 0.35, y, std::to_string(set_size[s]), ink, 10.0);
    plot.text(right - 0.75, y, set_names[s], ink, 11.0);
  }
  plot.x_limits(right - 1.6 - len - 0.8, static_cast<double>(std::max<std::size_t>(inter.size(), 1)) - 0.4)
      .y_limits(-0.4 - static_cast<double>(k) * row_h, 0.3 + H + 0.5);
  return plot;
}

std::vector<std::size_t> correlation_order(const std::vector<std::vector<double>>& r, bool cluster) {
  std::vector<std::size_t> order(r.size());
  std::iota(order.begin(), order.end(), 0);
  if (!cluster || r.size() < 3) return order;
  auto d = r;
  for (auto& row : d)
    for (auto& v : row) v = 1.0 - v;
  for (std::size_t i = 0; i < d.size(); ++i) d[i][i] = 0.0;
  return dendrogram_order(average_linkage(d));
}

RPlot correlation_plot(const std::vector<std::vector<double>>& r, const std::vector<std::string>& labels,
                       const CorrelationPlotOptions& options) {
  const std::size_t n = r.size();
  if (n == 0 || labels.size() != n) throw std::invalid_argument("correlation_plot: need one label per variable");
  for (const auto& row : r)
    if (row.size() != n) throw std::invalid_argument("correlation_plot: matrix must be square");
  const bool use_p = !options.p_values.empty();
  if (use_p) {
    if (options.p_values.size() != n) throw std::invalid_argument("correlation_plot: p_values must match r");
    for (const auto& row : options.p_values)
      if (row.size() != n) throw std::invalid_argument("correlation_plot: p_values must match r");
  }
  const auto order = correlation_order(r, options.cluster);
  const auto scale = ColorScale::diverging(-1.0, 1.0, 0.0);
  auto       plot  = RPlot::create();
  plot.title("").x_label("").y_label("").show_grid(false);
  std::vector<double> gx0, gy0, gx1, gy1, cx0, cy0, cx1, cy1;
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = 0; b < n; ++b) {
      if (options.lower_only && b > a) continue;
      const std::size_t i = order[a], j = order[b];
      const double      v = std::clamp(r[i][j], -1.0, 1.0);
      const double      x = static_cast<double>(b), y = static_cast<double>(n - 1 - a);
      const RGBA        c = scale(v);
      switch (options.glyph) {
        case CorrelationGlyph::square: {
          const double s = 0.45 * std::sqrt(std::abs(v));
          plot.polygon({x - s, x + s, x + s, x - s}, {y - s, y - s, y + s, y + s}, c, true);
          break;
        }
        case CorrelationGlyph::circle: {
          const double rad = 0.45 * std::sqrt(std::abs(v));
          std::vector<double> px, py;
          for (int t = 0; t < 48; ++t)
            px.push_back(x + rad * std::cos(2 * std::numbers::pi * t / 48)), py.push_back(y + rad * std::sin(2 * std::numbers::pi * t / 48));
          plot.polygon(px, py, c, true);
          break;
        }
        case CorrelationGlyph::ellipse: {
          const double d = std::acos(v);
          std::vector<double> px, py;
          for (int t = 0; t < 48; ++t) {
            const double u = 2 * std::numbers::pi * t / 48;
            px.push_back(x + 0.45 * std::cos(u + d / 2)), py.push_back(y + 0.45 * std::cos(u - d / 2));
          }
          plot.polygon(px, py, c, true);
          break;
        }
        case CorrelationGlyph::number:
          plot.polygon({x - 0.5, x + 0.5, x + 0.5, x - 0.5}, {y - 0.5, y - 0.5, y + 0.5, y + 0.5}, c, true);
          plot.text(x, y, format_value(v, 2), contrasting_text(c), 12.0);
          break;
      }
      if (use_p && i != j && options.p_values[i][j] > options.alpha) {
        cx0.push_back(x - 0.3), cy0.push_back(y - 0.3), cx1.push_back(x + 0.3), cy1.push_back(y + 0.3);
        cx0.push_back(x - 0.3), cy0.push_back(y + 0.3), cx1.push_back(x + 0.3), cy1.push_back(y - 0.3);
      }
    }
  }
  for (std::size_t k = 0; k <= n; ++k) {
    const double t = static_cast<double>(k) - 0.5;
    gx0.push_back(t), gy0.push_back(-0.5), gx1.push_back(t), gy1.push_back(static_cast<double>(n) - 0.5);
    gx0.push_back(-0.5), gy0.push_back(t), gx1.push_back(static_cast<double>(n) - 0.5), gy1.push_back(t);
  }
  plot.segments(gx0, gy0, gx1, gy1, RGBA{229, 231, 235}, 1.0);
  if (!cx0.empty()) plot.segments(cx0, cy0, cx1, cy1, RGBA{55, 65, 81}, 1.2);
  std::vector<double>      pos(n), ypos(n);
  std::vector<std::string> xl(n), yl(n);
  for (std::size_t a = 0; a < n; ++a) {
    pos[a]  = static_cast<double>(a);
    xl[a]   = labels[order[a]];
    ypos[a] = static_cast<double>(a);
    yl[a]   = labels[order[n - 1 - a]];
  }
  plot.x_ticks(pos, xl).y_ticks(ypos, yl);
  plot.x_limits(-0.5, static_cast<double>(n) - 0.5).y_limits(-0.5, static_cast<double>(n) - 0.5);
  if (options.color_bar) add_color_bar(plot, scale, {.label = "r", .ticks = {-1, -0.5, 0, 0.5, 1}});
  return plot;
}

} // namespace datamunge::graphics
