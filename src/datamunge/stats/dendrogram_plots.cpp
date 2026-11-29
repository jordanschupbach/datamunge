/// @file dendrogram_plots.cpp
/// @brief Dendrogram geometry and clustered heatmaps.

#include <datamunge/stats/dendrogram_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

namespace {

void check_history(const MergeHistory& m, std::size_t n) {
  if (n < 2 || m.size() != n - 1) throw std::invalid_argument("dendrogram: need leaves - 1 merges and at least 2 leaves");
  for (std::size_t t = 0; t < m.size(); ++t)
    if (m[t].cluster_a >= n + t || m[t].cluster_b >= n + t || m[t].cluster_a == m[t].cluster_b)
      throw std::invalid_argument("dendrogram: invalid child id");
}

const char* linkage_name(LinkageCriterion l) {
  switch (l) {
  case LinkageCriterion::Single: return "single";
  case LinkageCriterion::Complete: return "complete";
  case LinkageCriterion::Average: return "average";
  case LinkageCriterion::Ward: return "Ward";
  }
  return "";
}

} // namespace

std::vector<std::size_t> dendrogram_order(const MergeHistory& m, std::size_t n) {
  check_history(m, n);
  std::vector<std::size_t> order, stack{n + m.size() - 1};
  while (!stack.empty()) {
    const auto id = stack.back();
    stack.pop_back();
    if (id < n) { order.push_back(id); continue; }
    stack.push_back(m[id - n].cluster_b);
    stack.push_back(m[id - n].cluster_a);
  }
  return order;
}

void add_dendrogram(graphics::RPlot& plot, const MergeHistory& m, std::size_t n, DendrogramSide side, double base, double depth,
                    graphics::RGBA color, double width, const std::vector<graphics::RGBA>& merge_colors) {
  if (!(depth > 0)) throw std::invalid_argument("add_dendrogram: depth must be positive");
  const auto order = dendrogram_order(m, n);
  if (!merge_colors.empty() && merge_colors.size() != m.size()) throw std::invalid_argument("add_dendrogram: one colour per merge");
  double top = 0;
  for (const auto& g : m) top = std::max(top, g.distance);
  if (top <= 0) top = 1;
  const bool vertical_leaves = side == DendrogramSide::Left || side == DendrogramSide::Right;
  std::vector<double> pos(n + m.size()), h(n + m.size(), 0.0);
  for (std::size_t k = 0; k < n; ++k) pos[order[k]] = vertical_leaves ? static_cast<double>(n - 1 - k) : static_cast<double>(k);
  for (std::size_t t = 0; t < m.size(); ++t) {
    pos[n + t] = 0.5 * (pos[m[t].cluster_a] + pos[m[t].cluster_b]);
    h[n + t] = m[t].distance;
  }
  const double sign = side == DendrogramSide::Top || side == DendrogramSide::Right ? 1.0 : -1.0;
  const auto at = [&](double height) { return base + sign * depth * height / top; };
  // Group segments by colour so each colour is one series.
  std::vector<graphics::RGBA> colours;
  std::vector<std::array<std::vector<double>, 4>> groups;  // along0, across0, along1, across1
  const auto group = [&](graphics::RGBA c) -> std::array<std::vector<double>, 4>& {
    for (std::size_t g = 0; g < colours.size(); ++g)
      if (colours[g].r == c.r && colours[g].g == c.g && colours[g].b == c.b && colours[g].alpha == c.alpha) return groups[g];
    colours.push_back(c), groups.emplace_back();
    return groups.back();
  };
  for (std::size_t t = 0; t < m.size(); ++t) {
    auto& g = group(merge_colors.empty() ? color : merge_colors[t]);
    const double y = at(h[n + t]);
    for (auto c : {m[t].cluster_a, m[t].cluster_b}) g[0].push_back(pos[c]), g[1].push_back(at(h[c])), g[2].push_back(pos[c]), g[3].push_back(y);
    g[0].push_back(pos[m[t].cluster_a]), g[1].push_back(y), g[2].push_back(pos[m[t].cluster_b]), g[3].push_back(y);
  }
  for (std::size_t g = 0; g < groups.size(); ++g) {
    auto& [a0, b0, a1, b1] = groups[g];
    if (vertical_leaves) plot.segments(b0, a0, b1, a1, colours[g], width);
    else plot.segments(a0, b0, a1, b1, colours[g], width);
  }
}

std::vector<std::size_t> cut_tree(const MergeHistory& m, std::size_t n, std::size_t k) {
  const auto order = dendrogram_order(m, n);
  if (k < 1 || k > n) throw std::invalid_argument("cut_tree: k must be between 1 and the number of leaves");
  // Merges with index >= n - k are undone; every other node keeps its parent's cluster.
  std::vector<std::size_t> root_of(n + m.size());
  for (std::size_t id = 0; id < n + m.size(); ++id) root_of[id] = id;
  for (std::size_t t = 0; t + k < n; ++t)  // merges kept: 0 … n - k - 1
    for (auto c : {m[t].cluster_a, m[t].cluster_b}) root_of[c] = n + t;
  std::vector<std::size_t> top(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t r = i;
    while (root_of[r] != r) r = root_of[r];
    top[i] = r;
  }
  std::vector<std::size_t> label(n), seen;
  for (auto leaf : order) {
    const auto it = std::ranges::find(seen, top[leaf]);
    if (it == seen.end()) seen.push_back(top[leaf]);
    label[leaf] = static_cast<std::size_t>(std::ranges::find(seen, top[leaf]) - seen.begin());
  }
  return label;
}

graphics::RPlot plot_dendrogram_cut(const MergeHistory& m, std::size_t n, std::size_t k, const std::vector<std::string>& leaf_labels,
                                    std::optional<double> cophenetic) {
  if (k < 2) throw std::invalid_argument("plot_dendrogram_cut: k must be at least 2");
  const auto labels = cut_tree(m, n, k);
  if (!leaf_labels.empty() && leaf_labels.size() != n) throw std::invalid_argument("plot_dendrogram_cut: one label per leaf");
  const auto pal = graphics::class_palette();
  // A merge kept by the cut lies inside one cluster: colour it by that cluster.
  std::vector<std::size_t> any_leaf(n + m.size());
  for (std::size_t i = 0; i < n; ++i) any_leaf[i] = i;
  std::vector<graphics::RGBA> colours(m.size(), graphics::RGBA{148, 163, 184});
  for (std::size_t t = 0; t < m.size(); ++t) {
    any_leaf[n + t] = any_leaf[m[t].cluster_a];
    if (t + k < n) colours[t] = pal[labels[any_leaf[n + t]] % pal.size()];
  }
  double top = 0;
  for (const auto& g : m) top = std::max(top, g.distance);
  const double height = 0.5 * (m[n - k - 1].distance + m[n - k].distance);
  auto plot = graphics::RPlot::create();
  const double reach = top > 0 ? top : 1.0;
  add_dendrogram(plot, m, n, DendrogramSide::Right, 0.0, reach, {51, 65, 85}, 1.2, colours);
  plot.lines({height, height}, {-0.5, static_cast<double>(n) - 0.5}, graphics::RGBA{100, 116, 139}, 1.2);
  std::vector<std::size_t> size(k, 0);
  for (auto l : labels) ++size[l];
  std::string sizes;
  for (auto s : size) sizes += (sizes.empty() ? "" : ", ") + std::to_string(s);
  std::string sub = std::format("{} clusters at height {}: sizes {}", k, graphics::format_value(height, 4), sizes);
  if (cophenetic) sub += std::format("; cophenetic correlation {}", graphics::format_value(*cophenetic, 3));
  const auto order = dendrogram_order(m, n);
  std::vector<double> pos;
  std::vector<std::string> names;
  for (std::size_t q = 0; q < n; ++q) pos.push_back(static_cast<double>(n - 1 - q)), names.push_back(leaf_labels.empty() ? std::string() : leaf_labels[order[q]]);
  plot.y_ticks(pos, names);
  plot.y_limits(-0.6, static_cast<double>(n) - 0.4).x_limits(0, 1.05 * reach).show_grid(false)
      .title("Dendrogram cut").subtitle(sub).x_label("merge height").y_label("");
  return plot;
}

MergeHistory rotate_to_match(const MergeHistory& tree, std::size_t n, const std::vector<std::size_t>& reference) {
  check_history(tree, n);
  if (reference.size() != n) throw std::invalid_argument("rotate_to_match: reference must list every leaf once");
  std::vector<double> pos(n, -1.0);
  for (std::size_t q = 0; q < n; ++q) {
    if (reference[q] >= n || pos[reference[q]] >= 0) throw std::invalid_argument("rotate_to_match: reference must list every leaf once");
    pos[reference[q]] = static_cast<double>(q);
  }
  std::vector<double> sum(n + tree.size()), count(n + tree.size(), 1.0);
  for (std::size_t i = 0; i < n; ++i) sum[i] = pos[i];
  auto out = tree;
  for (std::size_t t = 0; t < out.size(); ++t) {
    auto& g = out[t];
    if (sum[g.cluster_a] / count[g.cluster_a] > sum[g.cluster_b] / count[g.cluster_b]) std::swap(g.cluster_a, g.cluster_b);
    sum[n + t] = sum[g.cluster_a] + sum[g.cluster_b], count[n + t] = count[g.cluster_a] + count[g.cluster_b];
  }
  return out;
}

double entanglement(const MergeHistory& a, const MergeHistory& b, std::size_t n) {
  const auto oa = dendrogram_order(a, n), ob = dendrogram_order(b, n);
  std::vector<double> pa(n), pb(n);
  for (std::size_t q = 0; q < n; ++q) pa[oa[q]] = static_cast<double>(q), pb[ob[q]] = static_cast<double>(q);
  double s = 0, worst = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::abs(pa[i] - pb[i]);
  for (std::size_t q = 0; q < n; ++q) worst += std::abs(static_cast<double>(q) - static_cast<double>(n - 1 - q));
  return worst > 0 ? s / worst : 0.0;
}

graphics::RPlot plot_tanglegram(const MergeHistory& a, const MergeHistory& b_in, std::size_t n, const std::vector<std::string>& leaf_labels,
                                 const std::string& left_title, const std::string& right_title, std::size_t k) {
  const auto oa = dendrogram_order(a, n);
  const auto b = rotate_to_match(b_in, n, oa);
  const auto ob = dendrogram_order(b, n);
  if (!leaf_labels.empty() && leaf_labels.size() != n) throw std::invalid_argument("plot_tanglegram: one label per leaf");
  const auto cl = cut_tree(a, n, k);
  const auto pal = graphics::class_palette();
  // Leaf k sits at y = n - 1 - k in both trees (first leaf on top).
  std::vector<double> ya(n), yb(n);
  for (std::size_t q = 0; q < n; ++q) ya[oa[q]] = static_cast<double>(n - 1 - q), yb[ob[q]] = static_cast<double>(n - 1 - q);
  auto plot = graphics::RPlot::create();
  const double gap = 0.5 * static_cast<double>(n) / 4.0 + 2.0, depth = 0.35 * static_cast<double>(n) + 2.0;
  add_dendrogram(plot, a, n, DendrogramSide::Left, -gap, depth);
  add_dendrogram(plot, b, n, DendrogramSide::Right, gap, depth);
  std::size_t crossing = 0;
  for (std::size_t i = 0; i < n; ++i) {
    bool crosses = false;
    for (std::size_t j = 0; j < n && !crosses; ++j) crosses = j != i && (ya[i] - ya[j]) * (yb[i] - yb[j]) < 0;
    crossing += crosses;
    plot.lines({-gap + 0.3, gap - 0.3}, {ya[i], yb[i]}, pal[cl[i] % pal.size()], 1.2);
  }
  if (!leaf_labels.empty()) {
    std::vector<double> pos;
    std::vector<std::string> names;
    for (std::size_t q = 0; q < n; ++q) pos.push_back(static_cast<double>(n - 1 - q)), names.push_back(leaf_labels[oa[q]]);
    plot.y_ticks(pos, names);
  } else {
    plot.y_ticks({}, {});
  }
  plot.text(-gap - 0.5 * depth, static_cast<double>(n) + 0.3, left_title, graphics::RGBA{15, 23, 42}, 14.0);
  plot.text(gap + 0.5 * depth, static_cast<double>(n) + 0.3, right_title, graphics::RGBA{15, 23, 42}, 14.0);
  plot.x_ticks({0.0}, {""}).x_limits(-gap - depth - 0.3, gap + depth + 0.3).y_limits(-0.8, static_cast<double>(n) + 1.0).show_grid(false)
      .title("Tanglegram").subtitle(std::format("entanglement {}; {} of {} lines cross another", graphics::format_value(entanglement(a, b, n), 3), crossing, n))
      .x_label("").y_label("");
  return plot;
}

MergeHistory merge_history(const std::vector<std::vector<double>>& data, LinkageCriterion linkage) {
  if (data.size() < 2 || data[0].empty()) throw std::invalid_argument("merge_history: need at least 2 non-empty rows");
  dstruct::DataFrame frame;
  std::vector<std::string> names;
  for (std::size_t j = 0; j < data[0].size(); ++j) {
    std::vector<double> col;
    for (const auto& r : data) {
      if (r.size() != data[0].size()) throw std::invalid_argument("merge_history: ragged rows");
      col.push_back(r[j]);
    }
    names.push_back("v" + std::to_string(j));
    frame.add_column(names.back(), col);
  }
  return AgglomerativeClustering(frame, names, {.n_clusters = 1, .linkage = linkage}).merge_history();
}

double cophenetic_correlation(const std::vector<std::vector<double>>& x, const MergeHistory& m) {
  const std::size_t n = x.size();
  if (n < 3) throw std::invalid_argument("cophenetic_correlation: need at least 3 rows");
  check_history(m, n);
  // Members of each cluster, and the cophenetic height of each pair when its clusters merge.
  std::vector<std::vector<std::size_t>> members(n + m.size());
  for (std::size_t i = 0; i < n; ++i) members[i] = {i};
  std::vector<double> coph(n * n, 0.0);
  for (std::size_t t = 0; t < m.size(); ++t) {
    const auto& A = members[m[t].cluster_a];
    const auto& B = members[m[t].cluster_b];
    for (auto i : A)
      for (auto j : B) coph[i * n + j] = coph[j * n + i] = m[t].distance;
    members[n + t] = A;
    members[n + t].insert(members[n + t].end(), B.begin(), B.end());
  }
  std::vector<double> d, c;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      double s = 0;
      for (std::size_t k = 0; k < x[i].size(); ++k) s += (x[i][k] - x[j][k]) * (x[i][k] - x[j][k]);
      d.push_back(std::sqrt(s)), c.push_back(coph[i * n + j]);
    }
  double md = 0, mc = 0;
  for (std::size_t k = 0; k < d.size(); ++k) md += d[k] / static_cast<double>(d.size()), mc += c[k] / static_cast<double>(d.size());
  double sdc = 0, sdd = 0, scc = 0;
  for (std::size_t k = 0; k < d.size(); ++k) sdc += (d[k] - md) * (c[k] - mc), sdd += (d[k] - md) * (d[k] - md), scc += (c[k] - mc) * (c[k] - mc);
  return sdd > 0 && scc > 0 ? sdc / std::sqrt(sdd * scc) : 0.0;
}

graphics::RPlot plot_clustered_heatmap(const std::vector<std::vector<double>>& values, const std::vector<std::string>& row_labels,
                                       const std::vector<std::string>& col_labels, const ClusteredHeatmapOptions& o) {
  const std::size_t r = values.size();
  if (r < 2 || values[0].size() < 2) throw std::invalid_argument("plot_clustered_heatmap: need at least a 2 x 2 matrix");
  const std::size_t c = values[0].size();
  for (const auto& row : values)
    if (row.size() != c) throw std::invalid_argument("plot_clustered_heatmap: ragged matrix");
  if (row_labels.size() != r || col_labels.size() != c) throw std::invalid_argument("plot_clustered_heatmap: one label per row and column");
  auto x = values;
  if (o.standardize_columns) {
    for (std::size_t j = 0; j < c; ++j) {
      double mu = 0, ss = 0;
      for (const auto& row : x) mu += row[j] / static_cast<double>(r);
      for (const auto& row : x) ss += (row[j] - mu) * (row[j] - mu);
      const double sd = std::sqrt(ss / static_cast<double>(r - 1));
      if (!(sd > 0)) throw std::invalid_argument("plot_clustered_heatmap: constant column " + col_labels[j]);
      for (auto& row : x) row[j] = (row[j] - mu) / sd;
    }
  }
  std::vector<std::vector<double>> xt(c, std::vector<double>(r));
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j) xt[j][i] = x[i][j];
  const auto rows_tree = merge_history(x, o.linkage), cols_tree = merge_history(xt, o.linkage);
  const auto ro = dendrogram_order(rows_tree, r), co = dendrogram_order(cols_tree, c);
  std::vector<std::vector<double>> ordered(r, std::vector<double>(c));
  std::vector<std::string> rl, cl;
  for (std::size_t i = 0; i < r; ++i) {
    rl.push_back(row_labels[ro[i]]);
    for (std::size_t j = 0; j < c; ++j) ordered[i][j] = x[ro[i]][co[j]];
  }
  for (std::size_t j = 0; j < c; ++j) cl.push_back(col_labels[co[j]]);
  graphics::HeatmapOptions h;
  std::vector<double> flat;
  for (const auto& row : ordered) flat.insert(flat.end(), row.begin(), row.end());
  const auto scale = o.standardize_columns ? graphics::ColorScale::fit_diverging(flat, 0.0) : graphics::ColorScale::fit(flat);
  h.row_labels = rl, h.col_labels = cl, h.scale = scale, h.color_bar = false;
  h.cell_border = graphics::RGBA{255, 255, 255, 0.0};
  auto plot = graphics::heatmap(ordered, h);
  // Dendrograms: rows to the left of the cells, columns above them.
  const double left_depth = std::max(1.5, 0.35 * static_cast<double>(c)), top_depth = std::max(1.5, 0.18 * static_cast<double>(r));
  add_dendrogram(plot, rows_tree, r, DendrogramSide::Left, -0.6, left_depth);
  add_dendrogram(plot, cols_tree, c, DendrogramSide::Top, static_cast<double>(r) - 0.4, top_depth);
  plot.x_limits(-0.6 - left_depth, static_cast<double>(c) - 0.5).y_limits(-0.5, static_cast<double>(r) - 0.4 + top_depth);
  // The colour bar extends the x limits to make room for itself, so it goes last.
  graphics::add_color_bar(plot, scale, {.label = o.color_bar_label});
  const std::vector<std::vector<double>>& source = x;
  const double cc = r >= 3 ? cophenetic_correlation(source, rows_tree) : 1.0;
  plot.title(o.title).subtitle(std::format("{} linkage; row cophenetic correlation {}", linkage_name(o.linkage), graphics::format_value(cc, 3)));
  return plot;
}

} // namespace datamunge::stats
