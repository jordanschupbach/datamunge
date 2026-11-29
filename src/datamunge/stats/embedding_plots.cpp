/// @file embedding_plots.cpp
/// @brief Annotated embedding scatter plots.

#include <datamunge/stats/embedding_plots.hpp>

#include <datamunge/geometry/convex_hull.hpp>
#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/isotonic_regression.hpp>
#include <datamunge/stats/silhouette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace datamunge::stats {

namespace {
double sd(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  double m = 0, s = 0;
  for (double a : v) m += a;
  m /= static_cast<double>(v.size());
  for (double a : v) s += (a - m) * (a - m);
  return std::sqrt(s / static_cast<double>(v.size() - 1));
}
std::vector<double> average_ranks(const std::vector<double>& v) {
  std::vector<std::size_t> idx(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) idx[i] = i;
  std::ranges::stable_sort(idx, [&](auto a, auto b) { return v[a] < v[b]; });
  std::vector<double> r(v.size());
  for (std::size_t i = 0; i < idx.size();) {
    std::size_t j = i;
    while (j + 1 < idx.size() && v[idx[j + 1]] == v[idx[i]]) ++j;
    for (std::size_t q = i; q <= j; ++q) r[idx[q]] = 0.5 * static_cast<double>(i + j) + 1.0;
    i = j + 1;
  }
  return r;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
  const double n = static_cast<double>(a.size());
  double ma = 0, mb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) ma += a[i], mb += b[i];
  ma /= n, mb /= n;
  double sab = 0, saa = 0, sbb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sab += (a[i] - ma) * (b[i] - mb), saa += (a[i] - ma) * (a[i] - ma), sbb += (b[i] - mb) * (b[i] - mb);
  return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
}

double row_distance(const linalg::DenseMatrix<double>& A, std::size_t i, std::size_t j) {
  double s = 0;
  for (std::size_t c = 0; c < A.cols(); ++c) s += (A(i, c) - A(j, c)) * (A(i, c) - A(j, c));
  return std::sqrt(s);
}
} // namespace

graphics::RPlot plot_embedding_annotated(const linalg::DenseMatrix<double>& E, const EmbeddingPlotOptions& o) {
  const std::size_t n = E.rows();
  if (o.column_x >= E.cols() || o.column_y >= E.cols()) throw std::invalid_argument("plot_embedding_annotated: embedding column out of range");
  if (!o.groups.empty() && o.groups.size() != n) throw std::invalid_argument("plot_embedding_annotated: one group per point");
  if (!o.values.empty() && o.values.size() != n) throw std::invalid_argument("plot_embedding_annotated: one value per point");
  if (!o.point_labels.empty() && o.point_labels.size() != n) throw std::invalid_argument("plot_embedding_annotated: one label per point");
  for (auto i : o.label_points)
    if (i >= n || o.point_labels.empty()) throw std::invalid_argument("plot_embedding_annotated: labelled points need point_labels and valid indices");
  if (!o.window.empty() && o.window.size() != 4) throw std::invalid_argument("plot_embedding_annotated: window needs {x0, x1, y0, y1}");
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = E(i, o.column_x), y[i] = E(i, o.column_y);
  auto plot = graphics::RPlot::create();
  const auto pal = graphics::class_palette();
  std::string sub = std::format("{} points", n);
  std::optional<graphics::ColorScale> scale;
  if (!o.groups.empty()) {
    std::vector<std::string> names;
    for (const auto& g : o.groups)
      if (std::ranges::find(names, g) == names.end()) names.push_back(g);
    std::vector<std::size_t> gid(n);
    for (std::size_t i = 0; i < n; ++i) gid[i] = static_cast<std::size_t>(std::ranges::find(names, o.groups[i]) - names.begin());
    double x0 = *std::ranges::min_element(x), x1 = *std::ranges::max_element(x), y0 = *std::ranges::min_element(y), y1 = *std::ranges::max_element(y);
    const double px = 0.08 * (x1 - x0 + 1e-12), py = 0.08 * (y1 - y0 + 1e-12);
    for (std::size_t g = 0; g < names.size(); ++g) {
      const auto col = pal[g % pal.size()];
      std::vector<double> gx, gy;
      std::vector<geometry::Point2D> pts;
      for (std::size_t i = 0; i < n; ++i)
        if (gid[i] == g) gx.push_back(x[i]), gy.push_back(y[i]), pts.push_back({x[i], y[i]});
      plot.points(gx, gy, std::format("{} ({})", names[g], gx.size()), col, 4.0);
      if (o.hulls && pts.size() >= 3) {
        const auto hull = geometry::convex_hull(pts);
        if (hull.size() >= 3) {
          std::vector<double> hx, hy;
          for (const auto& q : hull) hx.push_back(q.x), hy.push_back(q.y);
          hx.push_back(hull.front().x), hy.push_back(hull.front().y);
          plot.polygon(hx, hy, graphics::RGBA{col.r, col.g, col.b, 0.12}, true).lines(hx, hy, col, 1.3);
        }
      }
      if (o.density_contours && gx.size() >= 3) {
        const double hx = std::max(1.06 * sd(gx) * std::pow(static_cast<double>(gx.size()), -0.2), 1e-6 * (x1 - x0 + 1));
        const double hy = std::max(1.06 * sd(gy) * std::pow(static_cast<double>(gy.size()), -0.2), 1e-6 * (y1 - y0 + 1));
        const std::size_t m = 60;
        std::vector<double> ax(m), ay(m);
        for (std::size_t q = 0; q < m; ++q)
          ax[q] = x0 - px + (x1 - x0 + 2 * px) * static_cast<double>(q) / (m - 1), ay[q] = y0 - py + (y1 - y0 + 2 * py) * static_cast<double>(q) / (m - 1);
        std::vector<std::vector<double>> z(m, std::vector<double>(m, 0.0));  // z[y][x]
        double peak = 0;
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t c = 0; c < m; ++c) {
            double s = 0;
            for (std::size_t i = 0; i < gx.size(); ++i) s += std::exp(-0.5 * (std::pow((ax[c] - gx[i]) / hx, 2) + std::pow((ay[r] - gy[i]) / hy, 2)));
            z[r][c] = s, peak = std::max(peak, s);
          }
        // A darker shade of the group colour, so the line reads over the group's own points.
        const graphics::RGBA dark{static_cast<unsigned char>(col.r * 0.55), static_cast<unsigned char>(col.g * 0.55), static_cast<unsigned char>(col.b * 0.55)};
        if (peak > 0) plot.contour(ax, ay, z, 0.5 * peak, dark, 1.8);
      }
    }
    // Headroom above the points for the group legend.
    plot.y_limits(y0 - py, y1 + py + 0.06 * (y1 - y0 + 1e-12) * static_cast<double>(names.size() + 1));
    if (names.size() >= 2) {
      linalg::DenseMatrix<double> d(n, n);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) d(i, j) = std::hypot(x[i] - x[j], y[i] - y[j]);
      const auto sil = silhouette_analysis(d, gid);
      sub = std::format("{} groups; mean silhouette {} in the embedding", names.size(), graphics::format_value(sil.mean_width, 3));
    } else {
      sub = std::format("1 group; {} points", n);
    }
  } else if (!o.values.empty()) {
    for (double v : o.values)
      if (!std::isfinite(v)) throw std::invalid_argument("plot_embedding_annotated: values must be finite");
    const auto [lo, hi] = std::ranges::minmax(o.values);
    scale = graphics::ColorScale::sequential(lo, hi > lo ? hi : lo + 1);
    const std::size_t bins = 32;
    for (std::size_t b = 0; b < bins; ++b) {
      std::vector<double> bx, by;
      const double a = lo + (hi - lo) * static_cast<double>(b) / bins, c = lo + (hi - lo) * static_cast<double>(b + 1) / bins;
      for (std::size_t i = 0; i < n; ++i)
        if ((o.values[i] >= a && o.values[i] < c) || (b + 1 == bins && o.values[i] == hi)) bx.push_back(x[i]), by.push_back(y[i]);
      if (!bx.empty()) plot.points(bx, by, (*scale)(0.5 * (a + c)), 4.0);
    }
    sub = std::format("colour: {} from {} to {}", o.value_label.empty() ? std::string("value") : o.value_label, graphics::format_value(lo, 4),
                      graphics::format_value(hi, 4));
  } else {
    plot.points(x, y, graphics::RGBA{37, 99, 235}, 4.0);
  }
  if (!o.label_points.empty()) {
    const auto [xa, xb] = std::ranges::minmax(x);
    const double nudge = 0.012 * (xb - xa > 0 ? xb - xa : 1.0);
    for (auto i : o.label_points)
      plot.points({x[i]}, {y[i]}, graphics::RGBA{17, 24, 39}, 6.0).text(x[i] + nudge, y[i], o.point_labels[i], graphics::RGBA{17, 24, 39}, 12.0, 0.0);
  }
  plot.title(o.title).subtitle(sub)
      .x_label(o.x_label.empty() ? std::format("dimension {}", o.column_x + 1) : o.x_label)
      .y_label(o.y_label.empty() ? std::format("dimension {}", o.column_y + 1) : o.y_label);
  if (!o.window.empty()) plot.x_limits(o.window[0], o.window[1]).y_limits(o.window[2], o.window[3]);
  if (scale) {
    graphics::ColorBarOptions cb;
    cb.label = o.value_label;
    graphics::add_color_bar(plot, *scale, cb);  // last: it widens the x limits
  }
  return plot;
}

graphics::RLayout plot_neighbourhood_quality(const linalg::DenseMatrix<double>& data, const std::vector<NamedEmbedding>& embs, std::size_t max_k,
                                             std::size_t report_k) {
  if (embs.empty()) throw std::invalid_argument("plot_neighbourhood_quality: no embeddings");
  report_k = std::clamp<std::size_t>(report_k, 1, max_k);
  const auto pal = graphics::class_palette();
  auto t = graphics::RPlot::create(), c = graphics::RPlot::create();
  std::size_t bt = 0, bc = 0;
  double vt = -1, vc = -1;
  for (std::size_t e = 0; e < embs.size(); ++e) {
    const auto q = neighbourhood_quality(data, embs[e].embedding, max_k);
    std::vector<double> k(q.k.begin(), q.k.end());
    const auto col = pal[e % pal.size()];
    // Earlier series are drawn wider, so a later curve lying on top of one leaves its colour showing.
    const double width = 2.0 + 1.6 * static_cast<double>(embs.size() - 1 - e);
    t.lines(k, q.trustworthiness, embs[e].name, col, width);
    c.lines(k, q.continuity, embs[e].name, col, width);
    if (q.trustworthiness[report_k - 1] > vt) vt = q.trustworthiness[report_k - 1], bt = e;
    if (q.continuity[report_k - 1] > vc) vc = q.continuity[report_k - 1], bc = e;
  }
  for (auto* p : {&t, &c}) p->lines({static_cast<double>(report_k), static_cast<double>(report_k)}, {0.0, 1.0}, graphics::RGBA{148, 163, 184}, 1.0);
  t.title("Trustworthiness").subtitle(std::format("at k = {}: {} best ({})", report_k, embs[bt].name, graphics::format_value(vt, 3)))
      .x_label("neighbourhood size k").y_label("trustworthiness");
  c.title("Continuity").subtitle(std::format("at k = {}: {} best ({})", report_k, embs[bc].name, graphics::format_value(vc, 3)))
      .x_label("neighbourhood size k").y_label("continuity");
  double lo = 1;
  for (const auto* p : {&t, &c})
    for (const auto& s : p->series())
      if (s.label != "" || s.y.size() > 2)
        for (double v : s.y) lo = std::min(lo, v);
  // Headroom above 1 keeps the legend off the curves.
  for (auto* p : {&t, &c}) p->y_limits(std::max(0.0, lo - 0.05 * (1 - lo + 1e-9)), 1.0 + 0.35 * (1 - lo + 1e-9));
  return graphics::RLayout::create(1, 2).add(t).add(c);
}

graphics::RPlot plot_co_ranking(const linalg::DenseMatrix<double>& Q, std::size_t R, const std::string& title) {
  if (Q.rows() != Q.cols()) throw std::invalid_argument("plot_co_ranking: Q must be square");
  if (R == 0 || R > Q.rows()) throw std::invalid_argument("plot_co_ranking: max_rank out of range");
  std::vector<std::vector<double>> z(R, std::vector<double>(R));
  double diag = 0, intr = 0, extr = 0, total = 0;
  for (std::size_t a = 0; a < R; ++a) {
    for (std::size_t b = 0; b < R; ++b) z[a][b] = std::log1p(Q(a, b));
    for (std::size_t b = 0; b < Q.cols(); ++b) {
      total += Q(a, b);
      (b == a ? diag : b < a ? intr : extr) += Q(a, b);
    }
  }
  graphics::HeatmapOptions ho;
  ho.scale = graphics::ColorScale::sequential(0.0, std::max(1e-9, [&] { double m = 0; for (const auto& r : z) for (double v : r) m = std::max(m, v); return m; }()),
                                              {{255, 255, 255}, {96, 165, 250}, {30, 58, 138}});
  ho.cell_border = {255, 255, 255, 0.0};
  ho.color_bar_label = "log(1 + pairs)";
  auto plot = graphics::heatmap(z, ho);
  std::vector<double> pos;
  std::vector<std::string> lab;
  const std::size_t step = std::max<std::size_t>(1, R / 5);
  for (std::size_t r = 0; r < R; r += step) pos.push_back(static_cast<double>(r)), lab.push_back(std::to_string(r + 1));
  plot.x_ticks(pos, lab);
  std::vector<double> ypos;
  for (double p : pos) ypos.push_back(static_cast<double>(R - 1) - p);
  plot.y_ticks(ypos, lab);
  const auto pct = [&](double v) { return std::format("{:.1f}", 100 * v / std::max(total, 1.0)); };
  plot.title(title).subtitle(std::format("within rank {}: {}% on the diagonal, {}% intrusions, {}% extrusions", R, pct(diag), pct(intr), pct(extr)))
      .x_label("rank in the embedding").y_label("rank in the data");
  return plot;
}

ShepardDiagram shepard_diagram(const linalg::DenseMatrix<double>& X, const linalg::DenseMatrix<double>& Y) {
  const std::size_t n = X.rows();
  if (Y.rows() != n) throw std::invalid_argument("shepard_diagram: data and embedding have different row counts");
  if (n < 3) throw std::invalid_argument("shepard_diagram: need at least three rows");
  ShepardDiagram out;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) out.data_distance.push_back(row_distance(X, i, j)), out.embedded_distance.push_back(row_distance(Y, i, j));
  out.disparity = fit_isotonic(out.data_distance, out.embedded_distance).fitted();
  double num = 0, den = 0;
  for (std::size_t p = 0; p < out.disparity.size(); ++p) {
    const double d = out.embedded_distance[p];
    num += (d - out.disparity[p]) * (d - out.disparity[p]), den += d * d;
  }
  out.stress1 = den > 0 ? std::sqrt(num / den) : 0.0;
  out.spearman = pearson(average_ranks(out.data_distance), average_ranks(out.embedded_distance));
  return out;
}

graphics::RPlot plot_shepard_diagram(const linalg::DenseMatrix<double>& X, const linalg::DenseMatrix<double>& Y, const std::string& title) {
  const auto s = shepard_diagram(X, Y);
  const std::size_t m = s.data_distance.size();
  // Translucent, smaller points as the pair count grows, so dense regions read as darker.
  const double alpha = std::clamp(60.0 / std::sqrt(static_cast<double>(m)), 0.08, 0.8);
  const double size = m > 2000 ? 1.8 : 3.0;
  auto plot = graphics::RPlot::create();
  plot.points(s.data_distance, s.embedded_distance, graphics::RGBA{37, 99, 235, alpha}, size);
  std::vector<std::size_t> o(m);
  for (std::size_t i = 0; i < m; ++i) o[i] = i;
  std::ranges::stable_sort(o, [&](auto a, auto b) { return s.data_distance[a] < s.data_distance[b]; });
  std::vector<double> fx, fy;  // the step function, drawn as a staircase
  for (std::size_t q = 0; q < m; ++q) {
    const double xq = s.data_distance[o[q]], yq = s.disparity[o[q]];
    if (!fy.empty() && yq != fy.back()) fx.push_back(xq), fy.push_back(fy.back());
    fx.push_back(xq), fy.push_back(yq);
  }
  plot.lines(fx, fy, "isotonic fit", graphics::RGBA{234, 88, 12}, 2.2);
  plot.title(title).subtitle(std::format("stress-1 {}; Spearman {}; {} pairs", graphics::format_value(s.stress1, 3), graphics::format_value(s.spearman, 3), m))
      .x_label("distance in the data").y_label("distance in the embedding");
  return plot;
}

graphics::RLayout plot_shepard_comparison(const linalg::DenseMatrix<double>& X, const std::vector<NamedEmbedding>& embs) {
  if (embs.empty()) throw std::invalid_argument("plot_shepard_comparison: no embeddings");
  auto layout = graphics::RLayout::create(1, embs.size());
  for (const auto& e : embs) layout.add(plot_shepard_diagram(X, e.embedding, e.name));
  return layout;
}

linalg::DenseMatrix<double> euclidean_distances(const linalg::DenseMatrix<double>& P) {
  const std::size_t n = P.rows();
  linalg::DenseMatrix<double> D(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) D(i, j) = D(j, i) = row_distance(P, i, j);
  return D;
}

DimensionFit dimension_fit(const linalg::DenseMatrix<double>& R, const std::vector<linalg::DenseMatrix<double>>& embs) {
  const std::size_t n = R.rows();
  if (R.cols() != n) throw std::invalid_argument("dimension_fit: reference distances must be square");
  if (embs.empty()) throw std::invalid_argument("dimension_fit: no embeddings");
  std::vector<double> ref;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) ref.push_back(R(i, j));
  DimensionFit out;
  for (const auto& E : embs) {
    if (E.rows() != n) throw std::invalid_argument("dimension_fit: embedding row count differs from the reference");
    std::vector<double> d;
    d.reserve(ref.size());
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) d.push_back(row_distance(E, i, j));
    const double r = pearson(ref, d);
    const auto hat = fit_isotonic(ref, d).fitted();
    double num = 0, den = 0;
    for (std::size_t p = 0; p < d.size(); ++p) num += (d[p] - hat[p]) * (d[p] - hat[p]), den += d[p] * d[p];
    out.dimension.push_back(E.cols());
    out.residual_variance.push_back(1.0 - r * r);
    out.stress1.push_back(den > 0 ? std::sqrt(num / den) : 0.0);
  }
  return out;
}

graphics::RLayout plot_dimension_selection(const std::vector<NamedDimensionFit>& fits, double threshold) {
  if (fits.empty()) throw std::invalid_argument("plot_dimension_selection: no curves");
  const auto pal = graphics::class_palette();
  auto rv = graphics::RPlot::create(), st = graphics::RPlot::create();
  std::vector<std::string> parts;
  double dmin = 1e300, dmax = 0;
  for (std::size_t m = 0; m < fits.size(); ++m) {
    const auto& f = fits[m].fit;
    if (f.dimension.empty()) throw std::invalid_argument("plot_dimension_selection: empty curve");
    std::vector<double> d(f.dimension.begin(), f.dimension.end());
    const auto col = pal[m % pal.size()];
    rv.lines(d, f.residual_variance, fits[m].name, col, 2.0).points(d, f.residual_variance, col, 4.0);
    st.lines(d, f.stress1, fits[m].name, col, 2.0).points(d, f.stress1, col, 4.0);
    std::string pick = "none";
    for (std::size_t q = 0; q < d.size(); ++q)
      if (f.residual_variance[q] < threshold) { pick = std::format("d = {}", f.dimension[q]); break; }
    parts.push_back(std::format("{}: {}", fits[m].name, pick));
    dmin = std::min(dmin, d.front()), dmax = std::max(dmax, d.back());
  }
  rv.lines({dmin, dmax}, {threshold, threshold}, graphics::RGBA{148, 163, 184}, 1.0);
  std::string sub = std::format("below {}: ", graphics::format_value(threshold, 3));
  for (std::size_t q = 0; q < parts.size(); ++q) sub += (q ? "; " : "") + parts[q];
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (double d = dmin; d <= dmax + 1e-9; d += 1) ticks.push_back(d), labels.push_back(std::format("{}", d));
  double top_rv = threshold, top_st = 0;
  for (const auto& f : fits) {
    for (double v : f.fit.residual_variance) top_rv = std::max(top_rv, v);
    for (double v : f.fit.stress1) top_st = std::max(top_st, v);
  }
  // Headroom above the curves for the legend.
  rv.y_limits(0.0, 1.3 * top_rv + 1e-9);
  st.y_limits(0.0, 1.3 * top_st + 1e-9);
  for (auto* p : {&rv, &st}) p->x_ticks(ticks, labels).x_label("embedding dimension");
  rv.title("Residual variance").subtitle(sub).y_label("1 − R² of distances");
  st.title("Stress-1").y_label("stress-1 (isotonic)");
  return graphics::RLayout::create(1, 2).add(rv).add(st);
}

NeighbourGraph neighbour_graph(const linalg::DenseMatrix<double>& P, std::size_t k) {
  const std::size_t n = P.rows();
  if (k < 1 || k >= n) throw std::invalid_argument("neighbour_graph: k must satisfy 1 <= k < n");
  std::vector<std::pair<std::size_t, std::size_t>> e;
  std::vector<double> d(n);
  std::vector<std::size_t> idx(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) d[j] = j == i ? std::numeric_limits<double>::infinity() : row_distance(P, i, j);
    for (std::size_t j = 0; j < n; ++j) idx[j] = j;
    std::ranges::partial_sort(idx, idx.begin() + static_cast<std::ptrdiff_t>(k), [&](auto a, auto b) { return d[a] < d[b] || (d[a] == d[b] && a < b); });
    for (std::size_t q = 0; q < k; ++q) e.emplace_back(std::min(i, idx[q]), std::max(i, idx[q]));
  }
  std::ranges::sort(e);
  e.erase(std::unique(e.begin(), e.end()), e.end());
  std::vector<std::size_t> parent(n);
  for (std::size_t i = 0; i < n; ++i) parent[i] = i;
  const auto find = [&](std::size_t a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
  std::size_t comps = n;
  for (const auto& [a, b] : e) {
    const auto ra = find(a), rb = find(b);
    if (ra != rb) parent[ra] = rb, --comps;
  }
  return {k, std::move(e), comps};
}

graphics::RPlot plot_neighbour_graph(const linalg::DenseMatrix<double>& V, const NeighbourGraph& g, const NeighbourGraphPlotOptions& o) {
  const std::size_t n = V.rows();
  if (V.cols() < 2) throw std::invalid_argument("plot_neighbour_graph: view needs two columns");
  if (!o.values.empty() && o.values.size() != n) throw std::invalid_argument("plot_neighbour_graph: one value per point");
  std::vector<double> len;
  for (const auto& [a, b] : g.edges) {
    if (a >= n || b >= n) throw std::invalid_argument("plot_neighbour_graph: edge index out of range");
    len.push_back(std::hypot(V(a, 0) - V(b, 0), V(a, 1) - V(b, 1)));
  }
  double median = 0;
  if (!len.empty()) {
    auto s = len;
    std::ranges::nth_element(s, s.begin() + static_cast<std::ptrdiff_t>(s.size() / 2));
    median = s[s.size() / 2];
  }
  std::vector<double> x0, y0, x1, y1, lx0, ly0, lx1, ly1;
  for (std::size_t q = 0; q < g.edges.size(); ++q) {
    const auto [a, b] = g.edges[q];
    const bool is_long = len[q] > o.long_edge_factor * median;
    (is_long ? lx0 : x0).push_back(V(a, 0)), (is_long ? ly0 : y0).push_back(V(a, 1));
    (is_long ? lx1 : x1).push_back(V(b, 0)), (is_long ? ly1 : y1).push_back(V(b, 1));
  }
  auto plot = graphics::RPlot::create();
  if (!x0.empty()) plot.segments(x0, y0, x1, y1, graphics::RGBA{100, 116, 139, 0.45}, 0.8);
  std::vector<double> px(n), py(n);
  for (std::size_t i = 0; i < n; ++i) px[i] = V(i, 0), py[i] = V(i, 1);
  if (!o.values.empty()) plot.points_colored(px, py, graphics::value_colors(o.values), 3.0);
  else plot.points(px, py, graphics::RGBA{37, 99, 235}, 3.0);
  // On top, so shortcuts stand out; fainter when there are many, so the points stay visible.
  if (!lx0.empty())
    plot.segments(lx0, ly0, lx1, ly1, graphics::RGBA{234, 88, 12, std::clamp(12.0 / std::sqrt(static_cast<double>(lx0.size())), 0.15, 1.0)}, 1.2);
  plot.title(o.title).subtitle(std::format("{} edges (k = {}), {} component(s); {} long edge(s) (> {}× median)", g.edges.size(), g.k, g.components, lx0.size(),
                                           graphics::format_value(o.long_edge_factor, 3)))
      .x_label(o.x_label).y_label(o.y_label);
  return plot;
}

Procrustes2D procrustes_2d(const linalg::DenseMatrix<double>& E, const linalg::DenseMatrix<double>& R) {
  const std::size_t n = E.rows();
  if (R.rows() != n) throw std::invalid_argument("procrustes_2d: row counts differ");
  if (n < 2 || E.cols() < 2 || R.cols() < 2) throw std::invalid_argument("procrustes_2d: need at least two rows and two columns");
  double ex = 0, ey = 0, rx = 0, ry = 0;
  for (std::size_t i = 0; i < n; ++i) ex += E(i, 0), ey += E(i, 1), rx += R(i, 0), ry += R(i, 1);
  const double nd = static_cast<double>(n);
  ex /= nd, ey /= nd, rx /= nd, ry /= nd;
  // For centred y (embedding) and r (reference), the best rotation maximises Σ r·(Q y);
  // with a = Σ(y·r) and b = Σ(y × r) it is the angle atan2(b, a), achieving sqrt(a² + b²).
  const auto fit = [&](double flip) {
    double a = 0, b = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double yx = E(i, 0) - ex, yy = flip * (E(i, 1) - ey), qx = R(i, 0) - rx, qy = R(i, 1) - ry;
      a += yx * qx + yy * qy, b += yx * qy - yy * qx;
    }
    return std::pair{std::hypot(a, b), std::atan2(b, a)};
  };
  const auto [plain, th0] = fit(1.0);
  const auto [flipped, th1] = fit(-1.0);
  Procrustes2D out;
  out.reflected = flipped > plain + 1e-12;
  const double flip = out.reflected ? -1.0 : 1.0, theta = out.reflected ? th1 : th0, trace = std::max(plain, flipped);
  double syy = 0, srr = 0;
  for (std::size_t i = 0; i < n; ++i) {
    syy += std::pow(E(i, 0) - ex, 2) + std::pow(E(i, 1) - ey, 2);
    srr += std::pow(R(i, 0) - rx, 2) + std::pow(R(i, 1) - ry, 2);
  }
  out.scale = syy > 0 ? trace / syy : 1.0;
  out.size_ratio = syy > 0 ? std::sqrt(srr / syy) : 1.0;
  out.residual = syy > 0 && srr > 0 ? std::max(0.0, 1.0 - trace * trace / (syy * srr)) : 0.0;
  out.rotation_degrees = theta * 180.0 / std::numbers::pi;
  out.aligned = linalg::DenseMatrix<double>(n, 2);
  const double c = std::cos(theta), sn = std::sin(theta);
  for (std::size_t i = 0; i < n; ++i) {
    const double yx = E(i, 0) - ex, yy = flip * (E(i, 1) - ey);
    out.aligned(i, 0) = rx + out.scale * (c * yx - sn * yy);
    out.aligned(i, 1) = ry + out.scale * (sn * yx + c * yy);
  }
  return out;
}

graphics::RLayout plot_embedding_grid(const std::vector<NamedEmbedding>& embs, const EmbeddingGridOptions& o) {
  if (embs.empty()) throw std::invalid_argument("plot_embedding_grid: no embeddings");
  const std::size_t n = embs.front().embedding.rows(), cols = std::max<std::size_t>(1, std::min(o.columns, embs.size()));
  for (const auto& e : embs)
    if (e.embedding.rows() != n) throw std::invalid_argument("plot_embedding_grid: embeddings have different row counts");
  auto layout = graphics::RLayout::create((embs.size() + cols - 1) / cols, cols);
  for (std::size_t q = 0; q < embs.size(); ++q) {
    linalg::DenseMatrix<double> shown = embs[q].embedding;
    std::vector<std::string> parts;
    if (o.data.rows() > 0) parts.push_back(std::format("T({}) = {}", o.k, graphics::format_value(trustworthiness(o.data, embs[q].embedding, o.k), 3)));
    if (o.align && q > 0) {
      auto p = procrustes_2d(embs[q].embedding, embs.front().embedding);
      shown = std::move(p.aligned);
      // Rescale about the reference centroid so the panel keeps the reference's size.
      const auto& ref = embs.front().embedding;
      double cx = 0, cy = 0;
      for (std::size_t i = 0; i < n; ++i) cx += ref(i, 0), cy += ref(i, 1);
      cx /= static_cast<double>(n), cy /= static_cast<double>(n);
      const double f = p.scale > 0 ? p.size_ratio / p.scale : 1.0;
      for (std::size_t i = 0; i < n; ++i) shown(i, 0) = cx + f * (shown(i, 0) - cx), shown(i, 1) = cy + f * (shown(i, 1) - cy);
      parts.push_back(std::format("m² = {}", graphics::format_value(p.residual, 3)));
    }
    auto plot = plot_embedding_annotated(shown, {.groups = o.groups, .values = o.values, .value_label = o.value_label, .title = embs[q].name});
    if (!o.groups.empty()) {
      const auto sub = plot.subtitle_text();
      const auto at = sub.find("silhouette ");
      if (at != std::string::npos) {
        const auto rest = sub.substr(at + 11);
        parts.insert(parts.begin() + (o.data.rows() > 0 ? 1 : 0), "silhouette " + rest.substr(0, rest.find(' ')));
      }
    }
    std::string sub;
    for (std::size_t i = 0; i < parts.size(); ++i) sub += (i ? "; " : "") + parts[i];
    if (!sub.empty()) plot.subtitle(sub);
    layout.add(plot);
  }
  return layout;
}

graphics::RLayout plot_optimization_trace(const OptimizationTrace& t, const std::vector<std::string>& groups, std::size_t columns) {
  if (t.loss.empty() || t.loss.size() != t.iteration.size()) throw std::invalid_argument("plot_optimization_trace: need aligned, non-empty iteration and loss");
  if (t.snapshots.size() != t.snapshot_iteration.size()) throw std::invalid_argument("plot_optimization_trace: snapshots and snapshot_iteration differ in length");
  std::vector<double> it(t.iteration.begin(), t.iteration.end());
  auto loss = graphics::RPlot::create();
  loss.lines(it, t.loss, graphics::RGBA{37, 99, 235}, 2.0).points(it, t.loss, graphics::RGBA{37, 99, 235}, 2.5);
  const auto [lo, hi] = std::ranges::minmax(t.loss);
  std::string sub = std::format("{}: {} at step {}", t.loss_name, graphics::format_value(t.loss.front(), 4), t.iteration.front());
  if (t.phase_change > 0) {
    loss.lines({static_cast<double>(t.phase_change), static_cast<double>(t.phase_change)}, {lo, hi}, t.phase_label.empty() ? std::string("phase change") : t.phase_label,
               graphics::RGBA{148, 163, 184}, 1.2);
    // The last recorded value not after the phase change.
    std::optional<std::size_t> at;
    for (std::size_t q = 0; q < t.iteration.size(); ++q)
      if (t.iteration[q] <= t.phase_change) at = q;
    if (at && *at > 0 && *at + 1 < t.iteration.size()) sub += std::format(", {} at step {}", graphics::format_value(t.loss[*at], 4), t.iteration[*at]);
  }
  if (t.iteration.size() > 1) sub += std::format(", {} at step {}", graphics::format_value(t.loss.back(), 4), t.iteration.back());
  loss.title("Optimisation trace").subtitle(sub).x_label("steps").y_label(t.loss_name);
  if (hi > lo) loss.y_limits(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo));  // headroom for the legend
  const std::size_t cols = std::max<std::size_t>(1, columns), total = 1 + t.snapshots.size();
  auto layout = graphics::RLayout::create((total + cols - 1) / cols, std::min(cols, total));
  layout.add(loss);
  for (std::size_t q = 0; q < t.snapshots.size(); ++q) {
    auto p = plot_embedding_annotated(t.snapshots[q], {.groups = groups, .title = std::format("after {} steps", t.snapshot_iteration[q])});
    layout.add(p);
  }
  return layout;
}

graphics::RPlot plot_eigen_spectrum(const std::vector<double>& ev, std::size_t shown, std::size_t explained, const std::string& title) {
  if (ev.empty()) throw std::invalid_argument("plot_eigen_spectrum: no eigenvalues");
  double total = 0;
  std::size_t positive = 0;
  for (double v : ev) {
    if (!std::isfinite(v)) throw std::invalid_argument("plot_eigen_spectrum: eigenvalues must be finite");
    if (v > 0) total += v, ++positive;
  }
  if (positive == 0) throw std::invalid_argument("plot_eigen_spectrum: no positive eigenvalue");
  shown = std::clamp<std::size_t>(shown, 1, ev.size());
  explained = std::clamp<std::size_t>(explained, 1, ev.size());
  std::vector<double> pos, share, cum;
  double run = 0;
  for (std::size_t q = 0; q < shown; ++q) {
    const double v = std::max(0.0, ev[q]) / total * 100.0;
    run += v;
    pos.push_back(static_cast<double>(q + 1)), share.push_back(v), cum.push_back(run);
  }
  double first = 0;
  for (std::size_t q = 0; q < explained; ++q) first += std::max(0.0, ev[q]) / total * 100.0;
  auto plot = graphics::RPlot::create();
  plot.bars(pos, share, "eigenvalue share", graphics::RGBA{37, 99, 235}, 0.7)
      .lines(pos, cum, "cumulative", graphics::RGBA{234, 88, 12}, 2.0)
      .points(pos, cum, graphics::RGBA{234, 88, 12}, 3.5);
  std::vector<std::string> labels;
  for (double p : pos) labels.push_back(std::format("{}", p));
  plot.x_ticks(pos, labels).y_limits(0.0, 125.0)
      .title(title).subtitle(std::format("first {} explain {}%; {} of {} eigenvalues positive", explained, graphics::format_value(first, 3), positive, ev.size()))
      .x_label("component").y_label("% of positive eigenvalue total");
  return plot;
}

graphics::RLayout plot_projection_contours(const BatchProjector& project, const std::vector<double>& x, const std::vector<double>& y,
                                           const std::vector<std::size_t>& comps, const std::vector<std::string>& groups, std::size_t res) {
  if (x.empty() || x.size() != y.size()) throw std::invalid_argument("plot_projection_contours: x and y must be non-empty and equal in length");
  if (comps.empty()) throw std::invalid_argument("plot_projection_contours: no components");
  if (!groups.empty() && groups.size() != x.size()) throw std::invalid_argument("plot_projection_contours: one group per point");
  res = std::max<std::size_t>(res, 3);
  const auto [x0, x1] = std::ranges::minmax(x);
  const auto [y0, y1] = std::ranges::minmax(y);
  const double px = 0.1 * (x1 - x0 + 1e-12), py = 0.1 * (y1 - y0 + 1e-12);
  std::vector<double> gx(res), gy(res);
  for (std::size_t q = 0; q < res; ++q)
    gx[q] = x0 - px + (x1 - x0 + 2 * px) * static_cast<double>(q) / static_cast<double>(res - 1),
    gy[q] = y0 - py + (y1 - y0 + 2 * py) * static_cast<double>(q) / static_cast<double>(res - 1);
  linalg::DenseMatrix<double> grid(res * res, 2);
  for (std::size_t i = 0; i < res; ++i)
    for (std::size_t j = 0; j < res; ++j) grid(i * res + j, 0) = gx[i], grid(i * res + j, 1) = gy[j];
  const auto scores = project(grid);
  if (scores.rows() != res * res) throw std::invalid_argument("plot_projection_contours: projector returned the wrong number of rows");
  std::vector<std::string> names;
  for (const auto& g : groups)
    if (std::ranges::find(names, g) == names.end()) names.push_back(g);
  const auto pal = graphics::class_palette();
  auto layout = graphics::RLayout::create(1, comps.size());
  for (auto c : comps) {
    if (c >= scores.cols()) throw std::invalid_argument("plot_projection_contours: component out of range");
    std::vector<std::vector<double>> z(res, std::vector<double>(res));  // z[x][y]
    double lo = 1e300, hi = -1e300;
    for (std::size_t i = 0; i < res; ++i)
      for (std::size_t j = 0; j < res; ++j) z[i][j] = scores(i * res + j, c), lo = std::min(lo, z[i][j]), hi = std::max(hi, z[i][j]);
    auto plot = graphics::RPlot::create();
    graphics::FilledContourOptions fo;
    // Scores are centred, so zero is the natural midpoint when the range spans it.
    if (hi > lo) fo.scale = graphics::ColorScale::diverging(lo, hi, lo < 0 && hi > 0 ? 0.0 : 0.5 * (lo + hi));
    graphics::add_filled_contours(plot, gx, gy, z, fo);
    if (groups.empty()) {
      plot.points(x, y, graphics::RGBA{17, 24, 39}, 3.0);
    } else {
      for (std::size_t g = 0; g < names.size(); ++g) {
        std::vector<double> ax, ay;
        for (std::size_t i = 0; i < x.size(); ++i)
          if (groups[i] == names[g]) ax.push_back(x[i]), ay.push_back(y[i]);
        plot.points(ax, ay, names[g], pal[g % pal.size()], 3.5);
      }
    }
    plot.x_limits(gx.front(), gx.back()).y_limits(gy.front(), gy.back())
        .title(std::format("component {}", c + 1)).subtitle(std::format("range {} to {} over the window", graphics::format_value(lo, 3), graphics::format_value(hi, 3)))
        .x_label("input 1").y_label("input 2");
    layout.add(plot);
  }
  return layout;
}

graphics::RPlot plot_diffusion_decay(const std::vector<double>& ev, const std::vector<double>& times, double delta) {
  if (ev.empty() || times.empty()) throw std::invalid_argument("plot_diffusion_decay: need eigenvalues and times");
  if (!(delta > 0 && delta < 1)) throw std::invalid_argument("plot_diffusion_decay: delta must be in (0, 1)");
  for (double v : ev)
    if (!(v >= 0 && v <= 1)) throw std::invalid_argument("plot_diffusion_decay: eigenvalues must be in [0, 1]");
  for (double t : times)
    if (!(t >= 0)) throw std::invalid_argument("plot_diffusion_decay: times must be nonnegative");
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  std::vector<double> k;
  for (std::size_t q = 0; q < ev.size(); ++q) k.push_back(static_cast<double>(q + 1));
  std::string sub = std::format("δ = {}: ", graphics::format_value(delta, 3));
  for (std::size_t a = 0; a < times.size(); ++a) {
    std::vector<double> y;
    std::size_t kept = 0;
    const double first = std::pow(ev.front(), times[a]);
    for (double v : ev) {
      const double p = std::pow(v, times[a]);
      y.push_back(p);
      kept += p >= delta * first;
    }
    const auto col = pal[a % pal.size()];
    plot.lines(k, y, std::format("t = {}", graphics::format_value(times[a], 4)), col, 2.0).points(k, y, col, 4.0);
    sub += std::format("{}t = {} keeps {}", a ? "; " : "", graphics::format_value(times[a], 4), kept);
  }
  std::vector<std::string> labels;
  for (double q : k) labels.push_back(std::format("{}", q));
  plot.x_ticks(k, labels).y_limits(0.0, 1.3).title("Eigenvalue decay").subtitle(sub).x_label("nontrivial mode k").y_label("λ_k^t");
  return plot;
}

graphics::RLayout plot_diffusion_coordinates(const linalg::DenseMatrix<double>& psi, const std::vector<double>& ev, const std::vector<double>& times,
                                             const std::vector<std::string>& groups, const std::vector<double>& values, const std::string& value_label) {
  if (psi.cols() < 2 || ev.size() < 2) throw std::invalid_argument("plot_diffusion_coordinates: need two coordinates and two eigenvalues");
  if (times.empty()) throw std::invalid_argument("plot_diffusion_coordinates: no times");
  const std::size_t n = psi.rows();
  if (!groups.empty() && groups.size() != n) throw std::invalid_argument("plot_diffusion_coordinates: one group per point");
  if (!values.empty() && values.size() != n) throw std::invalid_argument("plot_diffusion_coordinates: one value per point");
  // Shared limits: the largest extent over all times.
  double lim = 0;
  std::vector<linalg::DenseMatrix<double>> at;
  for (double t : times) {
    if (!(t >= 0)) throw std::invalid_argument("plot_diffusion_coordinates: times must be nonnegative");
    linalg::DenseMatrix<double> e(n, 2);
    const double s1 = std::pow(ev[0], t), s2 = std::pow(ev[1], t);
    for (std::size_t i = 0; i < n; ++i) e(i, 0) = s1 * psi(i, 0), e(i, 1) = s2 * psi(i, 1), lim = std::max({lim, std::abs(e(i, 0)), std::abs(e(i, 1))});
    at.push_back(std::move(e));
  }
  lim = lim > 0 ? 1.08 * lim : 1.0;
  auto layout = graphics::RLayout::create(1, times.size());
  for (std::size_t a = 0; a < times.size(); ++a) {
    EmbeddingPlotOptions o;
    if (!groups.empty()) o.groups = groups;
    else o.values = values, o.value_label = value_label;
    o.title = std::format("t = {}", graphics::format_value(times[a], 4));
    o.x_label = "λ1^t ψ1";
    o.y_label = "λ2^t ψ2";
    o.window = {-lim, lim, -lim, (groups.empty() ? 1.0 : 1.35) * lim};
    auto p = plot_embedding_annotated(at[a], o);
    p.subtitle(std::format("axis 2 / axis 1 scale {}", graphics::format_value(std::pow(ev[1] / ev[0], times[a]), 3)));
    layout.add(p);
  }
  return layout;
}

} // namespace datamunge::stats
