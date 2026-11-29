/// @file cluster_plots.cpp
/// @brief Silhouette, elbow and gap-statistic plots.

#include <datamunge/stats/cluster_plots.hpp>

#include <datamunge/geometry/convex_hull.hpp>
#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <numeric>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/clustering_diagnostics.hpp>
#include <datamunge/plot/graph_charts.hpp>
#include <map>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace datamunge::stats {

graphics::RPlot plot_silhouette(const SilhouetteResult& r) {
  if (r.observations.empty()) throw std::invalid_argument("plot_silhouette: no observations");
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  double pos = 0;  // bars are placed downward from 0
  const double gap = std::max(2.0, std::round(0.04 * static_cast<double>(r.observations.size())));
  std::vector<double> ticks;
  std::vector<std::string> names;
  std::size_t negative = 0;
  for (std::size_t c = 0; c < r.clusters.size(); ++c) {
    std::vector<double> w;
    for (const auto& o : r.observations)
      if (o.cluster == r.clusters[c].label) w.push_back(o.width);
    std::ranges::sort(w, std::greater<>());
    std::vector<double> at;
    for (std::size_t i = 0; i < w.size(); ++i) at.push_back(-(pos + static_cast<double>(i)));
    negative += static_cast<std::size_t>(std::ranges::count_if(w, [](double v) { return v < 0; }));
    if (!w.empty()) plot.horizontal_bars(at, w, "", pal[c % pal.size()], 1.0);
    ticks.push_back(-(pos + 0.5 * static_cast<double>(w.size()) - 0.5));
    names.push_back(std::format("{} (n = {}, {})", r.clusters[c].label, r.clusters[c].count, graphics::format_value(r.clusters[c].mean_width, 3)));
    pos += static_cast<double>(w.size()) + gap;
  }
  const double bottom = -(pos - gap) - 0.5, top = 1.5;
  plot.lines({r.mean_width, r.mean_width}, {bottom, top}, graphics::RGBA{100, 116, 139}, 1.6);
  plot.lines({0, 0}, {bottom, top}, graphics::RGBA{30, 41, 59}, 1.0);
  const double lo = std::min(-0.1, std::ranges::min_element(r.observations, {}, &SilhouetteObservation::width)->width - 0.05);
  plot.x_limits(lo, 1.0).y_limits(bottom, top).y_ticks(ticks, names).show_grid(false)
      .title("Silhouette plot").subtitle(std::format("mean width {}; {} of {} widths negative", graphics::format_value(r.mean_width, 4), negative, r.observations.size()))
      .x_label("silhouette width").y_label("cluster (size, mean width)");
  return plot;
}

namespace {
void check_curve(const std::vector<double>& k, const std::vector<double>& w, const char* who) {
  if (k.size() != w.size()) throw std::invalid_argument(std::string(who) + ": sizes differ");
  if (k.size() < 3) throw std::invalid_argument(std::string(who) + ": need at least 3 counts");
  for (std::size_t i = 1; i < k.size(); ++i)
    if (!(k[i] > k[i - 1])) throw std::invalid_argument(std::string(who) + ": counts must increase");
}
} // namespace

std::size_t elbow_index(const std::vector<double>& k, const std::vector<double>& w) {
  check_curve(k, w, "elbow_index");
  const auto [w0, w1] = std::ranges::minmax(w);
  const double kr = k.back() - k.front(), wr = w1 > w0 ? w1 - w0 : 1.0;
  // Distance below the chord from the first to the last point, in unit-square coordinates.
  const double ax = 0, ay = (w.front() - w0) / wr, bx = 1, by = (w.back() - w0) / wr;
  std::size_t best = 0;
  double best_d = -1;
  for (std::size_t i = 0; i < k.size(); ++i) {
    const double px = (k[i] - k.front()) / kr, py = (w[i] - w0) / wr;
    const double chord = ay + (by - ay) * (px - ax) / (bx - ax);
    if (const double d = chord - py; d > best_d) best_d = d, best = i;
  }
  return best;
}

graphics::RPlot plot_elbow(const std::vector<double>& k, const std::vector<double>& w, const std::string& y_label) {
  const std::size_t e = elbow_index(k, w);
  const graphics::RGBA blue{37, 99, 235}, orange{234, 88, 12};
  auto plot = graphics::RPlot::create();
  plot.lines({k.front(), k.back()}, {w.front(), w.back()}, graphics::RGBA{148, 163, 184}, 1.2);
  plot.lines(k, w, blue, 2.0).points(k, w, blue, 5.0).points({k[e]}, {w[e]}, "elbow", orange, 9.0);
  std::vector<std::string> labels;
  for (double v : k) labels.push_back(graphics::format_value(v, 3));
  const double drop = w.front() != 0 ? 100.0 * (w.front() - w[e]) / w.front() : 0.0;
  plot.x_ticks(k, labels).title("Elbow plot")
      .subtitle(std::format("elbow at k = {}; WCSS falls by {:.0f}% from k = {}", graphics::format_value(k[e], 3), drop, graphics::format_value(k.front(), 3)))
      .x_label("number of clusters k").y_label(y_label);
  return plot;
}

graphics::RLayout plot_gap_statistic(const GapStatisticResult& r) {
  if (r.entries.empty()) throw std::invalid_argument("plot_gap_statistic: no entries");
  std::vector<double> k, obs, ref, gap, lo, hi, rlo, rhi;
  std::vector<std::string> labels;
  for (const auto& e : r.entries) {
    k.push_back(static_cast<double>(e.clusters)), labels.push_back(std::to_string(e.clusters));
    obs.push_back(e.log_dispersion), ref.push_back(e.reference_mean_log_dispersion), gap.push_back(e.gap);
    lo.push_back(e.gap - e.simulation_error), hi.push_back(e.gap + e.simulation_error);
    rlo.push_back(e.reference_mean_log_dispersion - e.simulation_error), rhi.push_back(e.reference_mean_log_dispersion + e.simulation_error);
  }
  const graphics::RGBA blue{37, 99, 235}, grey{100, 116, 139}, orange{234, 88, 12};
  auto left = graphics::RPlot::create();
  left.lines(k, obs, "observed", blue, 2.0).points(k, obs, blue, 5.0)
      .lines(k, ref, "reference mean", grey, 2.0).points(k, ref, grey, 5.0).error_bars(k, rlo, rhi, 0.12, grey, 1.4)
      .x_ticks(k, labels).title("Log dispersion").subtitle("the gap is the vertical distance").x_label("number of clusters k").y_label("log W(k)");
  auto right = graphics::RPlot::create();
  std::size_t sel = 0;
  for (std::size_t i = 0; i < k.size(); ++i)
    if (r.entries[i].clusters == r.selected_clusters) sel = i;
  right.lines(k, gap, blue, 2.0).error_bars(k, lo, hi, 0.12, blue, 1.6).points(k, gap, blue, 5.0)
      .points({k[sel]}, {gap[sel]}, "selected", orange, 9.0)
      .x_ticks(k, labels).title("Gap statistic")
      .subtitle(std::format("selected k = {}: first k with gap(k) ≥ gap(k+1) − s(k+1)", r.selected_clusters))
      .x_label("number of clusters k").y_label("gap ± 1 simulation error");
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(left).add(right).size(1100, 460).fit_panels();
  return layout;
}

ClusterValidity cluster_validity(const linalg::DenseMatrix<double>& X, const std::vector<std::size_t>& labels) {
  const std::size_t n = X.rows(), p = X.cols();
  if (n == 0 || labels.size() != n) throw std::invalid_argument("cluster_validity: need one label per row and at least one row");
  std::vector<std::size_t> ids(labels);
  std::ranges::sort(ids);
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  const std::size_t k = ids.size();
  if (k > 1 && k == n) throw std::invalid_argument("cluster_validity: every row is its own cluster");
  std::vector<std::size_t> g(n), size(k, 0);
  for (std::size_t i = 0; i < n; ++i) g[i] = static_cast<std::size_t>(std::ranges::lower_bound(ids, labels[i]) - ids.begin()), ++size[g[i]];
  std::vector<std::vector<double>> centre(k, std::vector<double>(p, 0.0));
  std::vector<double> grand(p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) centre[g[i]][j] += X(i, j) / static_cast<double>(size[g[i]]), grand[j] += X(i, j) / static_cast<double>(n);
  const auto dist = [&](std::size_t a, std::size_t b) {
    double s = 0;
    for (std::size_t j = 0; j < p; ++j) s += (X(a, j) - X(b, j)) * (X(a, j) - X(b, j));
    return std::sqrt(s);
  };
  ClusterValidity v;
  v.clusters = k;
  std::vector<double> scatter(k, 0.0);  // mean distance to centroid
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0;
    for (std::size_t j = 0; j < p; ++j) s += (X(i, j) - centre[g[i]][j]) * (X(i, j) - centre[g[i]][j]);
    v.wcss += s, scatter[g[i]] += std::sqrt(s) / static_cast<double>(size[g[i]]);
  }
  if (k < 2) return v;
  double between = 0;
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t j = 0; j < p; ++j) between += static_cast<double>(size[c]) * (centre[c][j] - grand[j]) * (centre[c][j] - grand[j]);
  v.calinski_harabasz = v.wcss > 0 ? (between / static_cast<double>(k - 1)) / (v.wcss / static_cast<double>(n - k))
                                   : std::numeric_limits<double>::infinity();
  for (std::size_t a = 0; a < k; ++a) {
    double worst = 0;
    for (std::size_t b = 0; b < k; ++b) {
      if (a == b) continue;
      double d = 0;
      for (std::size_t j = 0; j < p; ++j) d += (centre[a][j] - centre[b][j]) * (centre[a][j] - centre[b][j]);
      worst = std::max(worst, (scatter[a] + scatter[b]) / std::sqrt(d));
    }
    v.davies_bouldin += worst / static_cast<double>(k);
  }
  double min_between = std::numeric_limits<double>::infinity(), max_diameter = 0;
  linalg::DenseMatrix<double> D(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      const double d = dist(i, j);
      D(i, j) = D(j, i) = d;
      if (g[i] == g[j]) max_diameter = std::max(max_diameter, d);
      else min_between = std::min(min_between, d);
    }
  v.dunn = max_diameter > 0 ? min_between / max_diameter : std::numeric_limits<double>::infinity();
  v.silhouette = silhouette_analysis(D, labels).mean_width;
  return v;
}

std::vector<ClusterValidity> cluster_index_sweep(const linalg::DenseMatrix<double>& X, const std::vector<std::size_t>& ks,
                                                 const ClusterPartitioner& partition) {
  if (ks.empty()) throw std::invalid_argument("cluster_index_sweep: no counts");
  std::vector<ClusterValidity> out;
  for (std::size_t i = 0; i < ks.size(); ++i) {
    if (i > 0 && ks[i] <= ks[i - 1]) throw std::invalid_argument("cluster_index_sweep: counts must increase");
    if (ks[i] < 1 || ks[i] >= X.rows()) throw std::invalid_argument("cluster_index_sweep: each count must be in 1..rows-1");
    out.push_back(cluster_validity(X, partition(X, ks[i])));
  }
  return out;
}

graphics::RLayout plot_cluster_indices(const std::vector<ClusterValidity>& sweep) {
  std::vector<double> k;
  std::vector<std::string> labels;
  std::vector<const ClusterValidity*> rows;
  for (const auto& v : sweep)
    if (v.clusters >= 2) k.push_back(static_cast<double>(v.clusters)), labels.push_back(std::to_string(v.clusters)), rows.push_back(&v);
  if (rows.empty()) throw std::invalid_argument("plot_cluster_indices: no row with 2 or more clusters");
  struct Index {
    const char* title;
    double ClusterValidity::*field;
    bool higher;
  };
  const Index idx[]{{"Calinski–Harabasz", &ClusterValidity::calinski_harabasz, true},
                    {"Davies–Bouldin", &ClusterValidity::davies_bouldin, false},
                    {"Dunn", &ClusterValidity::dunn, true},
                    {"Mean silhouette", &ClusterValidity::silhouette, true}};
  const graphics::RGBA blue{37, 99, 235}, orange{234, 88, 12};
  auto layout = graphics::RLayout::create(1, 4);
  for (const auto& ix : idx) {
    std::vector<double> y;
    for (const auto* r : rows) y.push_back(r->*(ix.field));
    std::size_t best = 0;
    for (std::size_t i = 1; i < y.size(); ++i)
      if (ix.higher ? y[i] > y[best] : y[i] < y[best]) best = i;
    auto p = graphics::RPlot::create();
    p.lines(k, y, blue, 2.0).points(k, y, blue, 5.0).points({k[best]}, {y[best]}, orange, 9.0)
        .x_ticks(k, labels).title(ix.title)
        .subtitle(std::format("best k = {} ({} is better)", rows[best]->clusters, ix.higher ? "higher" : "lower"))
        .x_label("number of clusters k").y_label("index");
    layout.add(p);
  }
  layout.size(1500, 420).fit_panels();
  return layout;
}

graphics::RPlot plot_partition(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::size_t>& labels,
                               const std::vector<double>& cx, const std::vector<double>& cy, const PartitionPlotOptions& o) {
  const std::size_t n = x.size(), k = cx.size();
  if (n == 0 || y.size() != n || labels.size() != n) throw std::invalid_argument("plot_partition: x, y and labels must be non-empty and the same size");
  if (k == 0 || cy.size() != k) throw std::invalid_argument("plot_partition: centres must be non-empty and the same size");
  for (auto l : labels)
    if (l >= k) throw std::invalid_argument("plot_partition: label out of range");
  const auto nearest = [&](double u, double v) {
    std::size_t best = 0;
    double bd = std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < k; ++c)
      if (const double d = (u - cx[c]) * (u - cx[c]) + (v - cy[c]) * (v - cy[c]); d < bd) bd = d, best = c;
    return best;
  };
  auto box = o.box;
  if (!box) {
    auto [x0, x1] = std::ranges::minmax(x);
    auto [y0, y1] = std::ranges::minmax(y);
    x0 = std::min(x0, *std::ranges::min_element(cx)), x1 = std::max(x1, *std::ranges::max_element(cx));
    y0 = std::min(y0, *std::ranges::min_element(cy)), y1 = std::max(y1, *std::ranges::max_element(cy));
    const double px = std::max(1e-6, 0.06 * (x1 - x0)), py = std::max(1e-6, 0.08 * (y1 - y0));
    box = std::array<double, 4>{x0 - px, x1 + px, y0 - py, y1 + py};
  }
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  if (o.voronoi) {
    std::vector<graphics::RGB> fills;
    for (std::size_t c = 0; c < k; ++c) fills.push_back(graphics::tint(pal[c % pal.size()], 0.82));
    graphics::add_class_regions(plot, nearest, *box, std::max<std::size_t>(o.resolution, 2), fills);
  } else {
    plot.x_limits((*box)[0], (*box)[1]).y_limits((*box)[2], (*box)[3]);
  }
  std::size_t outside = 0;
  for (std::size_t c = 0; c < k; ++c) {
    std::vector<double> xs, ys;
    std::vector<geometry::Point2D> pts;
    for (std::size_t i = 0; i < n; ++i)
      if (labels[i] == c) xs.push_back(x[i]), ys.push_back(y[i]), pts.push_back({x[i], y[i]}), outside += nearest(x[i], y[i]) != c;
    if (xs.empty()) continue;
    plot.points(xs, ys, std::format("cluster {} (n = {})", c, xs.size()), pal[c % pal.size()], 4.0);
    if (o.hulls && pts.size() >= 3) {
      const auto hull = geometry::convex_hull(pts);
      if (hull.size() >= 3) {
        std::vector<double> hx, hy;
        for (const auto& q : hull) hx.push_back(q.x), hy.push_back(q.y);
        hx.push_back(hull.front().x), hy.push_back(hull.front().y);
        plot.lines(hx, hy, pal[c % pal.size()], 1.4);
      }
    }
  }
  // Centres: a dark cross over a white one, so they read on any fill.
  const double dx = 0.018 * ((*box)[1] - (*box)[0]), dy = 0.018 * ((*box)[3] - (*box)[2]);
  for (std::size_t c = 0; c < k; ++c) {
    for (const auto& [w, col] : {std::pair{4.0, graphics::RGBA{255, 255, 255}}, std::pair{2.0, graphics::RGBA{17, 24, 39}}}) {
      plot.lines({cx[c] - dx, cx[c] + dx}, {cy[c] - dy, cy[c] + dy}, col, w);
      plot.lines({cx[c] - dx, cx[c] + dx}, {cy[c] + dy, cy[c] - dy}, col, w);
    }
  }
  plot.title(o.title).subtitle(std::format("{} clusters; {} point{} outside {} centre's cell", k, outside, outside == 1 ? "" : "s", outside == 1 ? "its" : "their"))
      .x_label(o.x_label).y_label(o.y_label);
  return plot;
}

LloydTrace lloyd_trace(const linalg::DenseMatrix<double>& X, const std::vector<std::vector<double>>& initial, std::size_t max_iterations) {
  const std::size_t n = X.rows(), p = X.cols(), k = initial.size();
  if (n == 0 || k == 0) throw std::invalid_argument("lloyd_trace: data and initial centres must be non-empty");
  for (const auto& c : initial)
    if (c.size() != p) throw std::invalid_argument("lloyd_trace: each centre needs one value per column");
  LloydTrace t;
  auto centres = initial;
  std::vector<std::size_t> labels(n, k), previous;
  const auto assign = [&] {
    double wcss = 0;
    for (std::size_t i = 0; i < n; ++i) {
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t c = 0; c < k; ++c) {
        double d = 0;
        for (std::size_t j = 0; j < p; ++j) d += (X(i, j) - centres[c][j]) * (X(i, j) - centres[c][j]);
        if (d < best) best = d, labels[i] = c;
      }
      wcss += best;
    }
    return wcss;
  };
  for (std::size_t it = 0;; ++it) {
    t.centres.push_back(centres);
    t.wcss.push_back(assign());
    if (labels == previous) { t.converged = true; break; }
    if (it == max_iterations) break;
    previous = labels;
    std::vector<std::vector<double>> sum(k, std::vector<double>(p, 0.0));
    std::vector<std::size_t> count(k, 0);
    for (std::size_t i = 0; i < n; ++i) {
      ++count[labels[i]];
      for (std::size_t j = 0; j < p; ++j) sum[labels[i]][j] += X(i, j);
    }
    for (std::size_t c = 0; c < k; ++c)
      if (count[c])
        for (std::size_t j = 0; j < p; ++j) centres[c][j] = sum[c][j] / static_cast<double>(count[c]);
  }
  t.labels = labels;
  return t;
}

graphics::RLayout plot_lloyd_trace(const linalg::DenseMatrix<double>& X, const LloydTrace& t, std::size_t i, std::size_t j,
                                   const std::vector<std::string>& names) {
  if (t.centres.empty() || t.labels.size() != X.rows() || t.wcss.size() != t.centres.size())
    throw std::invalid_argument("plot_lloyd_trace: trace does not match the data");
  for (const auto& state : t.centres)
    for (const auto& c : state)
      if (c.size() != X.cols()) throw std::invalid_argument("plot_lloyd_trace: trace does not match the data");
  if (i >= X.cols() || j >= X.cols() || i == j) throw std::invalid_argument("plot_lloyd_trace: columns must be distinct and in range");
  if (!names.empty() && names.size() != X.cols()) throw std::invalid_argument("plot_lloyd_trace: one name per column");
  const auto name = [&](std::size_t c) { return names.empty() ? "x" + std::to_string(c + 1) : names[c]; };
  const std::size_t k = t.centres[0].size();
  const auto pal = graphics::class_palette();
  auto left = graphics::RPlot::create();
  for (std::size_t c = 0; c < k; ++c) {
    std::vector<double> xs, ys;
    for (std::size_t r = 0; r < X.rows(); ++r)
      if (t.labels[r] == c) xs.push_back(X(r, i)), ys.push_back(X(r, j));
    if (!xs.empty()) left.points(xs, ys, graphics::tint(pal[c % pal.size()], 0.45), 3.5);
  }
  for (std::size_t c = 0; c < k; ++c) {
    std::vector<double> px, py;
    for (const auto& s : t.centres) px.push_back(s[c][i]), py.push_back(s[c][j]);
    const auto col = pal[c % pal.size()];
    left.lines(px, py, std::format("centre {}", c), col, 2.2).points(px, py, col, 4.0);
    left.points({px.front()}, {py.front()}, graphics::RGBA{255, 255, 255}, 6.0).points({px.front()}, {py.front()}, col, 3.0);
    left.points({px.back()}, {py.back()}, graphics::RGBA{17, 24, 39}, 8.0).points({px.back()}, {py.back()}, col, 5.5);
  }
  const std::size_t updates = t.centres.size() - 1;
  left.title("Centre paths").subtitle(std::format("{} update{}; {}", updates, updates == 1 ? "" : "s", t.converged ? "converged" : "not converged"))
      .x_label(name(i)).y_label(name(j));
  std::vector<double> it;
  for (std::size_t s = 0; s < t.wcss.size(); ++s) it.push_back(static_cast<double>(s));
  auto right = graphics::RPlot::create();
  const graphics::RGBA blue{37, 99, 235};
  right.lines(it, t.wcss, blue, 2.0).points(it, t.wcss, blue, 5.0).title("Objective")
      .subtitle(std::format("WCSS {} → {}", graphics::format_value(t.wcss.front(), 4), graphics::format_value(t.wcss.back(), 4)))
      .x_label("iteration").y_label("WCSS");
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(left).add(right).size(1100, 480).fit_panels();
  return layout;
}

ClusterProfile cluster_profile(const linalg::DenseMatrix<double>& X, const std::vector<std::size_t>& labels) {
  const std::size_t n = X.rows(), p = X.cols();
  if (n < 2 || labels.size() != n) throw std::invalid_argument("cluster_profile: need one label per row and at least 2 rows");
  ClusterProfile out;
  out.labels = labels;
  std::ranges::sort(out.labels);
  out.labels.erase(std::unique(out.labels.begin(), out.labels.end()), out.labels.end());
  const std::size_t k = out.labels.size();
  std::vector<double> mu(p, 0.0), sd(p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) mu[j] += X(i, j) / static_cast<double>(n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) sd[j] += (X(i, j) - mu[j]) * (X(i, j) - mu[j]) / static_cast<double>(n - 1);
  for (auto& s : sd) s = std::sqrt(s);
  out.sizes.assign(k, 0);
  out.mean.assign(k, std::vector<double>(p, 0.0));
  for (std::size_t i = 0; i < n; ++i) {
    const auto c = static_cast<std::size_t>(std::ranges::lower_bound(out.labels, labels[i]) - out.labels.begin());
    ++out.sizes[c];
    for (std::size_t j = 0; j < p; ++j) out.mean[c][j] += X(i, j);
  }
  out.z.assign(k, std::vector<double>(p, 0.0));
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t j = 0; j < p; ++j) {
      out.mean[c][j] /= static_cast<double>(out.sizes[c]);
      out.z[c][j] = sd[j] > 0 ? (out.mean[c][j] - mu[j]) / sd[j] : 0.0;
    }
  return out;
}

graphics::RPlot plot_cluster_profile(const ClusterProfile& prof, const std::vector<std::string>& names) {
  if (prof.z.empty() || prof.z[0].empty()) throw std::invalid_argument("plot_cluster_profile: empty profile");
  if (names.size() != prof.z[0].size()) throw std::invalid_argument("plot_cluster_profile: one name per feature");
  std::vector<std::string> rows;
  std::vector<std::vector<std::string>> text;
  std::size_t bc = 0, bj = 0;
  for (std::size_t c = 0; c < prof.z.size(); ++c) {
    rows.push_back(std::format("cluster {} (n = {})", prof.labels[c], prof.sizes[c]));
    std::vector<std::string> t;
    for (std::size_t j = 0; j < names.size(); ++j) {
      t.push_back(graphics::format_value(prof.mean[c][j], 3));
      if (std::abs(prof.z[c][j]) > std::abs(prof.z[bc][bj])) bc = c, bj = j;
    }
    text.push_back(std::move(t));
  }
  double lim = 0;
  for (const auto& r : prof.z)
    for (double v : r) lim = std::max(lim, std::abs(v));
  graphics::HeatmapOptions o;
  o.row_labels = rows, o.col_labels = names, o.diverging = true, o.center = 0.0, o.cell_text = text;
  o.color_bar_label = "z-score of the mean";
  auto plot = graphics::heatmap(prof.z, o);
  plot.title("Cluster profiles").subtitle(std::format("largest |z|: {} in cluster {} (z = {})", names[bj], prof.labels[bc], graphics::format_value(prof.z[bc][bj], 3)));
  return plot;
}

ClusterStability cluster_bootstrap_stability(const linalg::DenseMatrix<double>& X, std::size_t k, const ClusterPartitioner& partition,
                                             std::size_t bootstraps, std::uint64_t seed) {
  const std::size_t n = X.rows(), d = X.cols();
  if (n == 0 || k == 0 || bootstraps == 0) throw std::invalid_argument("cluster_bootstrap_stability: need rows, k > 0 and at least one bootstrap");
  ClusterStability out;
  out.labels = partition(X, k);
  if (out.labels.size() != n) throw std::invalid_argument("cluster_bootstrap_stability: partition must label every row");
  std::size_t kk = 0;
  for (auto l : out.labels) kk = std::max(kk, l + 1);
  out.sizes.assign(kk, 0);
  for (auto l : out.labels) ++out.sizes[l];
  out.jaccard.assign(kk, {});
  out.dissolved.assign(kk, 0);
  random::SplitMix64 rng(seed);
  std::vector<std::size_t> draw(n);
  linalg::DenseMatrix<double> boot(n, d);
  for (std::size_t b = 0; b < bootstraps; ++b) {
    for (std::size_t i = 0; i < n; ++i) {
      draw[i] = static_cast<std::size_t>(rng.next_u64() % n);
      for (std::size_t j = 0; j < d; ++j) boot(i, j) = X(draw[i], j);
    }
    const auto bl = partition(boot, k);
    if (bl.size() != n) throw std::invalid_argument("cluster_bootstrap_stability: partition must label every row");
    // Distinct drawn rows and the resample cluster of each (first occurrence).
    std::vector<long> rc(n, -1);
    std::size_t bk = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (rc[draw[i]] < 0) rc[draw[i]] = static_cast<long>(bl[i]);
      bk = std::max(bk, bl[i] + 1);
    }
    std::vector<std::size_t> rsize(bk, 0);
    for (std::size_t i = 0; i < n; ++i)
      if (rc[i] >= 0) ++rsize[static_cast<std::size_t>(rc[i])];
    for (std::size_t c = 0; c < kk; ++c) {
      std::vector<std::size_t> inter(bk, 0);
      std::size_t present = 0;
      for (std::size_t i = 0; i < n; ++i)
        if (rc[i] >= 0 && out.labels[i] == c) ++present, ++inter[static_cast<std::size_t>(rc[i])];
      if (present == 0) continue;
      double best = 0;
      for (std::size_t r = 0; r < bk; ++r)
        if (rsize[r] > 0) best = std::max(best, static_cast<double>(inter[r]) / static_cast<double>(present + rsize[r] - inter[r]));
      out.jaccard[c].push_back(best);
      out.dissolved[c] += best <= 0.5;
    }
  }
  for (const auto& v : out.jaccard) out.mean.push_back(v.empty() ? std::nan("") : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()));
  return out;
}

graphics::RPlot plot_cluster_stability(const ClusterStability& s) {
  const std::size_t k = s.jaccard.size();
  if (k == 0 || std::ranges::any_of(s.jaccard, [](const auto& v) { return v.empty(); }))
    throw std::invalid_argument("plot_cluster_stability: every cluster needs stability values");
  const auto pal = graphics::class_palette();
  std::vector<std::string> ticks;
  for (std::size_t c = 0; c < k; ++c)
    ticks.push_back(std::format("cluster {} (n = {})", c + 1, c < s.sizes.size() ? s.sizes[c] : 0));
  auto plot = graphics::RPlot::boxplot(s.jaccard, ticks, graphics::RGBA{148, 163, 184});
  for (double ref : {0.5, 0.6, 0.75})
    plot.lines({-0.6, static_cast<double>(k) - 0.4}, {ref, ref}, graphics::RGBA{100, 116, 139, ref == 0.5 ? 1.0 : 0.5}, ref == 0.5 ? 1.4 : 0.9);
  std::string means, dissolved;
  std::size_t worst = 0;
  double worst_mean = 2.0;
  for (std::size_t c = 0; c < k; ++c) {
    const double x = static_cast<double>(c);  // boxplot() puts box c at x = c
    std::size_t dc = 0;
    for (double v : s.jaccard[c]) dc += v <= 0.5;
    dissolved += (dissolved.empty() ? "" : ", ") + std::to_string(dc);
    const auto col = pal[c % pal.size()];
    std::vector<double> jx;
    for (std::size_t b = 0; b < s.jaccard[c].size(); ++b) jx.push_back(x - 0.18 + 0.36 * static_cast<double>((b * 37) % 101) / 100.0);
    plot.points(jx, s.jaccard[c], graphics::RGBA{col.r, col.g, col.b, 0.55}, 3.0);
    const double m = std::accumulate(s.jaccard[c].begin(), s.jaccard[c].end(), 0.0) / static_cast<double>(s.jaccard[c].size());
    plot.points({x}, {m}, c == 0 ? "mean" : "", graphics::RGBA{17, 24, 39}, 9.0);
    means += (means.empty() ? "" : ", ") + graphics::format_value(m, 3);
    if (m < worst_mean) worst_mean = m, worst = c;
  }
  plot.x_limits(-0.6, static_cast<double>(k) - 0.4).y_limits(0, 1.05).title("Bootstrap cluster stability")
      .subtitle(std::format("mean Jaccard {}; dissolved (≤ 0.5) {} times; least stable: cluster {}", means, dissolved, worst + 1)).x_label("").y_label("best Jaccard match in a resample");
  return plot;
}

std::vector<std::size_t> match_cluster_labels(const std::vector<std::size_t>& ref, const std::vector<std::size_t>& lab) {
  if (ref.size() != lab.size()) throw std::invalid_argument("match_cluster_labels: partitions must have the same length");
  if (lab.empty()) return {};
  const std::size_t R = *std::ranges::max_element(ref) + 1, L = *std::ranges::max_element(lab) + 1;
  std::vector<std::vector<std::size_t>> n(L, std::vector<std::size_t>(R, 0));
  std::vector<std::size_t> size(L, 0);
  for (std::size_t i = 0; i < lab.size(); ++i) ++n[lab[i]][ref[i]], ++size[lab[i]];
  std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> pairs;  // (overlap, label, reference)
  for (std::size_t l = 0; l < L; ++l)
    for (std::size_t r = 0; r < R; ++r)
      if (n[l][r] > 0) pairs.push_back({n[l][r], l, r});
  std::ranges::sort(pairs, [](const auto& a, const auto& b) {
    if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
    return std::tie(std::get<1>(a), std::get<2>(a)) < std::tie(std::get<1>(b), std::get<2>(b));
  });
  constexpr auto none = static_cast<std::size_t>(-1);
  std::vector<std::size_t> to(L, none);
  std::vector<char> used(R, 0);
  for (const auto& [ov, l, r] : pairs)
    if (to[l] == none && !used[r]) to[l] = r, used[r] = 1;
  std::vector<std::size_t> rest;
  for (std::size_t l = 0; l < L; ++l)
    if (to[l] == none && size[l] > 0) rest.push_back(l);
  std::ranges::stable_sort(rest, [&](std::size_t a, std::size_t b) { return size[a] > size[b]; });
  std::size_t next = R;
  for (auto l : rest) to[l] = next++;
  std::vector<std::size_t> out(lab.size());
  for (std::size_t i = 0; i < lab.size(); ++i) out[i] = to[lab[i]];
  return out;
}

graphics::RPlot plot_cluster_contingency(const std::vector<int>& labels, const std::vector<std::string>& classes) {
  const auto agree = cluster_agreement(labels, classes);
  std::vector<std::string> cls;
  for (const auto& c : classes)
    if (std::ranges::find(cls, c) == cls.end()) cls.push_back(c);
  std::vector<int> ids(labels);
  std::ranges::sort(ids);
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::map<int, std::vector<double>> counts;
  for (auto id : ids) counts[id].assign(cls.size(), 0.0);
  for (std::size_t i = 0; i < labels.size(); ++i) counts[labels[i]][static_cast<std::size_t>(std::ranges::find(cls, classes[i]) - cls.begin())] += 1;
  const auto major = [&](int id) { return static_cast<std::size_t>(std::ranges::max_element(counts[id]) - counts[id].begin()); };
  const auto total = [&](int id) { return std::accumulate(counts[id].begin(), counts[id].end(), 0.0); };
  std::ranges::stable_sort(ids, [&](int a, int b) {
    if ((a < 0) != (b < 0)) return b < 0;  // noise last
    if (major(a) != major(b)) return major(a) < major(b);
    return total(a) > total(b);
  });
  std::vector<std::vector<double>> z;
  graphics::HeatmapOptions ho;
  for (auto id : ids) {
    z.push_back(counts[id]);
    ho.row_labels.push_back(id < 0 ? std::format("noise ({})", static_cast<std::size_t>(total(id)))
                                   : std::format("cluster {} ({})", id + 1, static_cast<std::size_t>(total(id))));
  }
  ho.col_labels = cls;
  ho.show_values = true;
  ho.digits = 0;
  ho.scale = graphics::ColorScale::sequential(0.0, std::max(1.0, [&] { double m = 0; for (const auto& r : z) for (double v : r) m = std::max(m, v); return m; }()),
                                              {{255, 255, 255}, {147, 197, 253}, {30, 64, 175}});
  ho.color_bar_label = "count";
  auto plot = graphics::heatmap(z, ho);
  plot.title("Clusters against classes")
      .subtitle(std::format("adjusted Rand {}; purity {}", graphics::format_value(agree.adjusted_rand, 3), graphics::format_value(agree.purity, 3)))
      .x_label("class").y_label("cluster (size)");
  return plot;
}

graphics::RPlot plot_cluster_alluvial(const std::vector<std::vector<std::size_t>>& solutions, const std::vector<std::string>& titles,
                                      const std::vector<std::string>& classes) {
  if (solutions.empty() || titles.size() != solutions.size()) throw std::invalid_argument("plot_cluster_alluvial: one title per solution");
  if (solutions.size() + (classes.empty() ? 0 : 1) < 2) throw std::invalid_argument("plot_cluster_alluvial: need at least two stages");
  const std::size_t n = solutions.front().size();
  for (const auto& s : solutions)
    if (s.size() != n) throw std::invalid_argument("plot_cluster_alluvial: solutions must have the same length");
  if (!classes.empty() && classes.size() != n) throw std::invalid_argument("plot_cluster_alluvial: one class per observation");
  std::vector<std::vector<std::size_t>> matched{solutions.front()};
  for (std::size_t s = 1; s < solutions.size(); ++s) matched.push_back(match_cluster_labels(matched.back(), solutions[s]));
  std::vector<std::vector<std::string>> stages;
  std::vector<std::string> heads;
  if (!classes.empty()) stages.push_back(classes), heads.push_back("class");
  for (std::size_t s = 0; s < matched.size(); ++s) {
    std::vector<std::string> st;
    for (auto l : matched[s]) st.push_back(std::format("{}", l + 1));
    stages.push_back(st), heads.push_back(titles[s]);
  }
  auto plot = graphics::alluvial(stages, heads);
  std::string moves;
  for (std::size_t s = 1; s < matched.size(); ++s) {
    std::size_t m = 0;
    for (std::size_t i = 0; i < n; ++i) m += matched[s][i] != matched[s - 1][i];
    moves += (moves.empty() ? "" : ", ") + std::to_string(m);
  }
  plot.title("Cluster solutions compared")
      .subtitle(moves.empty() ? std::string("one solution against the classes") : std::format("observations changing cluster between solutions: {}", moves));
  return plot;
}

} // namespace datamunge::stats
