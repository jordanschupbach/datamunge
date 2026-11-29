/// @file margin_plots.cpp
/// @brief Margin, kernel and neighbour classifier plots.

#include <datamunge/stats/margin_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/model_selection_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>
#include <numeric>
#include <numbers>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_margin(const std::vector<double>& gx, const std::vector<double>& gy, const std::vector<std::vector<double>>& f,
                  const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& sign,
                  const std::vector<char>& support, const std::vector<double>& point_f, const MarginPlotOptions& o) {
  if (gx.size() < 2 || gy.size() < 2 || f.size() != gy.size()) throw std::invalid_argument("plot_margin: f must be indexed [y][x] over the grid");
  for (const auto& row : f)
    if (row.size() != gx.size()) throw std::invalid_argument("plot_margin: f must be indexed [y][x] over the grid");
  const std::size_t n = x.size();
  if (y.size() != n || sign.size() != n || (!support.empty() && support.size() != n) || (!point_f.empty() && point_f.size() != n))
    throw std::invalid_argument("plot_margin: point vectors must have equal lengths");
  for (int s : sign)
    if (s != 1 && s != -1) throw std::invalid_argument("plot_margin: signs must be -1 or +1");
  auto p = RPlot::create();
  const RGBA neg_fill{219, 234, 254}, pos_fill{254, 226, 226};
  // Shade the sign of f as cells, merging runs along x.
  for (std::size_t j = 0; j < gy.size(); ++j) {
    const double y0 = j == 0 ? gy[0] : 0.5 * (gy[j - 1] + gy[j]), y1 = j + 1 == gy.size() ? gy[j] : 0.5 * (gy[j] + gy[j + 1]);
    std::size_t start = 0;
    for (std::size_t i = 1; i <= gx.size(); ++i) {
      if (i < gx.size() && (f[j][i] >= 0) == (f[j][start] >= 0)) continue;
      const double x0 = start == 0 ? gx[0] : 0.5 * (gx[start - 1] + gx[start]);
      const double x1 = i == gx.size() ? gx.back() : 0.5 * (gx[i - 1] + gx[i]);
      p.polygon({x0, x1, x1, x0}, {y0, y0, y1, y1}, f[j][start] >= 0 ? pos_fill : neg_fill, true);
      start = i;
    }
  }
  for (double level : o.extra_levels) p.contour(gx, gy, f, level, RGBA{148, 163, 184, 0.6}, 0.8);
  p.contour(gx, gy, f, -1.0, kGrey, 1.4).contour(gx, gy, f, 1.0, kGrey, 1.4).contour(gx, gy, f, 0.0, kInk, 2.2);
  std::vector<double> sx, sy, nx, ny, qx, qy;
  std::size_t n_support = 0, inside = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!support.empty() && support[i]) sx.push_back(x[i]), sy.push_back(y[i]), ++n_support;
    (sign[i] > 0 ? qx : nx).push_back(x[i]);
    (sign[i] > 0 ? qy : ny).push_back(y[i]);
    if (!point_f.empty() && sign[i] * point_f[i] < 1.0 - 1e-9) ++inside;
  }
  if (!sx.empty()) p.points(sx, sy, kInk, 8.5);
  p.points(nx, ny, o.negative_name, RGBA{37, 99, 235, 0.9}, 5.0).points(qx, qy, o.positive_name, RGBA{220, 38, 38, 0.9}, 5.0);
  std::string sub = std::format("{} support vectors", n_support);
  if (!point_f.empty()) sub += std::format("; {} points inside the margin", inside);
  p.title(o.title).subtitle(sub).x_label(o.x_label).y_label(o.y_label).x_limits(gx.front(), gx.back()).y_limits(gy.front(), gy.back());
  return p;
}

SVMGridSearch svm_grid_search(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& costs,
                              const std::vector<double>& gammas, SVMOptions base, std::size_t folds, std::uint64_t seed) {
  if (costs.empty() || gammas.empty()) throw std::invalid_argument("svm_grid_search: need at least one cost and one gamma");
  for (double v : costs)
    if (!(v > 0)) throw std::invalid_argument("svm_grid_search: costs must be positive");
  for (double v : gammas)
    if (!(v > 0)) throw std::invalid_argument("svm_grid_search: gammas must be positive");
  const auto parts = kfold_indices(data.nrows(), folds, seed);
  std::vector<dstruct::DataFrame> train_folds, test_folds;
  for (std::size_t k = 0; k < parts.size(); ++k) {
    std::vector<std::size_t> rest;
    for (std::size_t m = 0; m < parts.size(); ++m)
      if (m != k) rest.insert(rest.end(), parts[m].begin(), parts[m].end());
    std::ranges::sort(rest);
    train_folds.push_back(data.take_rows(rest));
    test_folds.push_back(data.take_rows(parts[k]));
  }
  SVMGridSearch out{.costs = costs, .gammas = gammas,
                    .accuracy = std::vector(gammas.size(), std::vector<double>(costs.size())),
                    .accuracy_se = std::vector(gammas.size(), std::vector<double>(costs.size())),
                    .support = std::vector(gammas.size(), std::vector<double>(costs.size())), .best_gamma = 0, .best_cost = 0};
  const double K = static_cast<double>(parts.size());
  for (std::size_t g = 0; g < gammas.size(); ++g)
    for (std::size_t c = 0; c < costs.size(); ++c) {
      base.cost = costs[c], base.gamma = gammas[g];
      double sum = 0, sum2 = 0, sv = 0;
      for (std::size_t k = 0; k < parts.size(); ++k) {
        const SVM model(train_folds[k], formula, base);
        const double acc = 1.0 - model.error(test_folds[k]);
        sum += acc, sum2 += acc * acc, sv += static_cast<double>(model.num_support_vectors());
      }
      const double mean = sum / K;
      out.accuracy[g][c] = mean;
      out.accuracy_se[g][c] = K > 1 ? std::sqrt(std::max(0.0, (sum2 - K * mean * mean) / (K - 1)) / K) : 0.0;
      out.support[g][c] = sv / K;
    }
  const double tol = 1e-12;
  for (std::size_t g = 0; g < gammas.size(); ++g)
    for (std::size_t c = 0; c < costs.size(); ++c) {
      const double a = out.accuracy[g][c], b = out.accuracy[out.best_gamma][out.best_cost];
      const bool better = a > b + tol || (std::abs(a - b) <= tol && out.support[g][c] < out.support[out.best_gamma][out.best_cost] - tol);
      if (better) out.best_gamma = g, out.best_cost = c;
    }
  return out;
}

RLayout plot_svm_grid(const SVMGridSearch& s) {
  if (s.accuracy.empty() || s.accuracy[0].empty()) throw std::invalid_argument("plot_svm_grid: empty search");
  auto acc = plot_hyperparameter_grid(s.costs, s.gammas, s.accuracy, "cost C", "gamma");
  acc.title("Cross-validated accuracy");
  std::vector<std::string> rows, cols;
  for (double v : s.gammas) rows.push_back(graphics::format_value(v, 4));
  for (double v : s.costs) cols.push_back(graphics::format_value(v, 4));
  std::vector<double> flat;
  for (const auto& r : s.support) flat.insert(flat.end(), r.begin(), r.end());
  auto sv = graphics::heatmap(s.support, {.row_labels = rows, .col_labels = cols,
                                          .scale = graphics::ColorScale::fit(flat, graphics::viridis_colors(256)),
                                          .show_values = true, .digits = 1, .color_bar_label = "support vectors"});
  const auto outline = [&](RPlot& p) {
    const double cx = static_cast<double>(s.best_cost), cy = static_cast<double>(s.gammas.size() - 1 - s.best_gamma);
    p.segments({cx - 0.5, cx + 0.5, cx + 0.5, cx - 0.5}, {cy - 0.5, cy - 0.5, cy + 0.5, cy + 0.5},
               {cx + 0.5, cx + 0.5, cx - 0.5, cx - 0.5}, {cy - 0.5, cy + 0.5, cy + 0.5, cy - 0.5}, RGBA{220, 38, 38}, 3.0);
  };
  outline(sv);
  sv.title("Mean support vectors").x_label("cost C").y_label("gamma")
      .subtitle(std::format("chosen: C = {}, gamma = {} (accuracy {}, {} support vectors)", cols[s.best_cost], rows[s.best_gamma],
                            graphics::format_value(s.accuracy[s.best_gamma][s.best_cost], 4),
                            graphics::format_value(s.support[s.best_gamma][s.best_cost], 3)));
  auto layout = RLayout::create(1, 2);
  layout.add(acc).add(sv).size(1300, 520).fit_panels();
  return layout;
}

RPlot plot_kernel_matrix(const linalg::DenseMatrix<double>& K, const std::vector<std::string>& labels, const std::string& title) {
  const std::size_t n = K.rows();
  if (n == 0 || K.cols() != n || labels.size() != n) throw std::invalid_argument("plot_kernel_matrix: K must be square with one label per row");
  std::vector<std::string> order_names;
  for (const auto& l : labels)
    if (std::ranges::find(order_names, l) == order_names.end()) order_names.push_back(l);
  std::vector<std::size_t> perm(n);
  for (std::size_t i = 0; i < n; ++i) perm[i] = i;
  const auto rank = [&](std::size_t i) { return std::ranges::find(order_names, labels[i]) - order_names.begin(); };
  std::ranges::stable_sort(perm, [&](std::size_t a, std::size_t b) { return rank(a) < rank(b); });
  std::vector<std::vector<double>> M(n, std::vector<double>(n));
  double within = 0, between = 0;
  std::size_t nw = 0, nb = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      M[i][j] = K(perm[i], perm[j]);
      if (i == j) continue;
      if (labels[perm[i]] == labels[perm[j]]) within += M[i][j], ++nw;
      else between += M[i][j], ++nb;
    }
  auto p = graphics::heatmap(M, {.color_bar_label = "K", .cell_border = RGBA{255, 255, 255, 0.0}});
  // Block boundaries: row i sits at y = n − 1 − i, column j at x = j.
  const double lo = -0.5, hi = static_cast<double>(n) - 0.5;
  std::size_t start = 0;
  std::vector<double> tick_pos;
  std::vector<std::string> tick_lab;
  for (std::size_t i = 1; i <= n; ++i) {
    if (i < n && labels[perm[i]] == labels[perm[start]]) continue;
    tick_pos.push_back(0.5 * (static_cast<double>(start) + static_cast<double>(i) - 1));
    tick_lab.push_back(labels[perm[start]]);
    if (i < n) {
      const double b = static_cast<double>(i) - 0.5, yb = static_cast<double>(n) - 0.5 - static_cast<double>(i);
      p.segments({b, lo}, {lo, yb}, {b, hi}, {hi, yb}, kInk, 1.5);
    }
    start = i;
  }
  std::vector<double> ytick;
  for (double t : tick_pos) ytick.push_back(static_cast<double>(n) - 1 - t);
  p.x_ticks(tick_pos, tick_lab).y_ticks(ytick, tick_lab);
  std::string sub = std::format("mean within class {}", graphics::format_value(nw ? within / static_cast<double>(nw) : 0.0, 3));
  if (nb) sub += std::format(", between classes {}", graphics::format_value(between / static_cast<double>(nb), 3));
  p.title(title).subtitle(sub);
  return p;
}

RLayout plot_neighbors(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::string>& labels,
                       double qx, double qy, const std::vector<std::size_t>& nb, const std::vector<double>& dist,
                       const NeighborPlotOptions& o) {
  const std::size_t n = x.size();
  if (y.size() != n || labels.size() != n) throw std::invalid_argument("plot_neighbors: x, y and labels must have equal lengths");
  if (nb.empty() || dist.size() != nb.size()) throw std::invalid_argument("plot_neighbors: need one distance per neighbour");
  for (std::size_t i = 0; i < nb.size(); ++i)
    if (nb[i] >= n || !(dist[i] >= 0)) throw std::invalid_argument("plot_neighbors: neighbour row out of range or negative distance");
  std::vector<std::string> classes = labels;
  std::ranges::sort(classes);
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  const auto& base_pal = graphics::class_palette();
  std::vector<RGBA> pal;
  for (std::size_t c = 0; c < classes.size(); ++c) pal.push_back(base_pal[c % base_pal.size()]);
  const auto cls = [&](const std::string& l) { return static_cast<std::size_t>(std::ranges::lower_bound(classes, l) - classes.begin()); };
  if (o.zoom != 0 && !(o.zoom >= 1)) throw std::invalid_argument("plot_neighbors: zoom must be 0 or at least 1");
  const double r = *std::ranges::max_element(dist);
  // The plot core does not clip, so a zoomed panel draws only the points inside its window.
  const bool zoomed = o.zoom > 0 && r > 0;
  const auto inside = [&](std::size_t i) {
    return !zoomed || (std::abs(x[i] - qx) <= o.zoom * r * o.x_scale && std::abs(y[i] - qy) <= o.zoom * r * o.y_scale);
  };
  auto left = RPlot::create();
  for (std::size_t c = 0; c < classes.size(); ++c) {
    std::vector<double> cx, cy;
    for (std::size_t i = 0; i < n; ++i)
      if (labels[i] == classes[c] && inside(i)) cx.push_back(x[i]), cy.push_back(y[i]);
    if (cx.empty()) continue; // a class entirely outside the zoom window
    RGBA col = pal[c];
    col.alpha = 0.45;
    left.points(cx, cy, classes[c], col, 3.5);
  }
  // Neighbourhood boundary at the k-th distance.
  std::vector<double> ex, ey;
  for (int t = 0; t <= 96; ++t) {
    const double a = 2 * std::numbers::pi * t / 96.0;
    ex.push_back(qx + r * o.x_scale * std::cos(a)), ey.push_back(qy + r * o.y_scale * std::sin(a));
  }
  left.lines(ex, ey, kGrey, 1.4);
  std::vector<double> x0, y0, x1, y1;
  std::vector<double> votes(classes.size(), 0.0);
  const bool exact = o.weighted && std::ranges::any_of(dist, [](double d) { return d == 0; });
  for (std::size_t i = 0; i < nb.size(); ++i) {
    x0.push_back(qx), y0.push_back(qy), x1.push_back(x[nb[i]]), y1.push_back(y[nb[i]]);
    const double w = !o.weighted ? 1.0 : exact ? (dist[i] == 0 ? 1.0 : 0.0) : 1.0 / dist[i];
    votes[cls(labels[nb[i]])] += w;
  }
  left.segments(x0, y0, x1, y1, RGBA{55, 65, 81, 0.7}, 1.1);
  for (std::size_t c = 0; c < classes.size(); ++c) {
    std::vector<double> cx, cy;
    for (std::size_t i : nb)
      if (labels[i] == classes[c]) cx.push_back(x[i]), cy.push_back(y[i]);
    if (!cx.empty()) left.points(cx, cy, pal[c], 6.0);
  }
  const double hx = 0.12 * r * o.x_scale, hy = 0.12 * r * o.y_scale; // query cross
  left.segments({qx - hx, qx - hx}, {qy - hy, qy + hy}, {qx + hx, qx + hx}, {qy + hy, qy - hy}, kInk, 2.5);
  left.title(o.title.empty() ? std::format("k = {} neighbours of the query", nb.size()) : o.title)
      .subtitle(std::format("neighbourhood radius {} (distance units)", graphics::format_value(r, 3)))
      .x_label(o.x_label).y_label(o.y_label);
  if (zoomed)
    left.x_limits(qx - o.zoom * r * o.x_scale, qx + o.zoom * r * o.x_scale).y_limits(qy - o.zoom * r * o.y_scale, qy + o.zoom * r * o.y_scale);
  const double total = std::accumulate(votes.begin(), votes.end(), 0.0);
  std::size_t win = 0;
  for (std::size_t c = 1; c < classes.size(); ++c)
    if (votes[c] > votes[win] + 1e-12 * total) win = c;
  auto right = RPlot::create();
  for (std::size_t c = 0; c < classes.size(); ++c)
    right.polygon({c - 0.35, c + 0.35, c + 0.35, c - 0.35}, {0, 0, votes[c] / total, votes[c] / total}, pal[c], true);
  std::vector<double> pos;
  for (std::size_t c = 0; c < classes.size(); ++c) pos.push_back(static_cast<double>(c));
  right.x_ticks(pos, classes).y_limits(0, 1).x_limits(-0.6, static_cast<double>(classes.size()) - 0.4)
      .title(o.weighted ? "Vote share (1/d weights)" : "Vote share")
      .subtitle(o.weighted ? std::format("predicted {} (share {})", classes[win], graphics::format_value(votes[win] / total, 3))
                           : std::format("predicted {} ({} of {} votes)", classes[win], static_cast<std::size_t>(votes[win]), nb.size()))
      .x_label("").y_label("share");
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1150, 500).fit_panels();
  return layout;
}

ValidationCurve knn_validation_curve(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& ks,
                                     KNNClassifierOptions base, std::size_t folds, std::uint64_t seed) {
  if (ks.empty()) throw std::invalid_argument("knn_validation_curve: need at least one k");
  for (double k : ks)
    if (!(k >= 1) || k != std::floor(k)) throw std::invalid_argument("knn_validation_curve: each k must be a positive integer");
  const auto error = [](const KNNClassifier& m, const dstruct::DataFrame& d, const std::string& response) {
    const auto pred = m.predict(d);
    const auto truth = d.get_column<std::string>(response).values();
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < pred.size(); ++i) wrong += pred[i] != truth[i];
    return static_cast<double>(wrong) / static_cast<double>(pred.size());
  };
  const std::string response = Formula(formula).response_name();
  return validation_curve(
      data.nrows(), ks,
      [&](double k, const std::vector<std::size_t>& train, const std::vector<std::size_t>& test) {
        auto o = base;
        o.k = static_cast<std::size_t>(k);
        const auto tr = data.take_rows(train), te = data.take_rows(test);
        const KNNClassifier m(tr, formula, o);
        return std::array<double, 2>{error(m, tr, response), error(m, te, response)};
      },
      {.folds = folds, .seed = seed, .lower_is_better = true, .larger_is_simpler = true});
}

RPlot plot_linear_boundary(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& label,
                           const std::vector<LinearBoundary>& bs, const std::string& x_label, const std::string& y_label,
                           const std::string& negative_name, const std::string& positive_name) {
  const std::size_t n = x.size();
  if (n == 0 || y.size() != n || label.size() != n) throw std::invalid_argument("plot_linear_boundary: x, y and label must be non-empty and equal in length");
  if (bs.empty()) throw std::invalid_argument("plot_linear_boundary: no boundaries");
  for (int l : label)
    if (l != 1 && l != -1) throw std::invalid_argument("plot_linear_boundary: labels must be -1 or +1");
  for (const auto& b : bs)
    if (b.w1 == 0 && b.w2 == 0) throw std::invalid_argument("plot_linear_boundary: zero weight vector");
  const auto [xmin_it, xmax_it] = std::ranges::minmax_element(x);
  const auto [ymin_it, ymax_it] = std::ranges::minmax_element(y);
  const double px = 0.12 * std::max(1e-9, *xmax_it - *xmin_it), py = 0.12 * std::max(1e-9, *ymax_it - *ymin_it);
  const double x0 = *xmin_it - px, x1 = *xmax_it + px, y0 = *ymin_it - py, y1 = *ymax_it + py;
  double cx = 0, cy = 0;
  for (std::size_t i = 0; i < n; ++i) cx += x[i] / static_cast<double>(n), cy += y[i] / static_cast<double>(n);
  auto p = RPlot::create();
  std::vector<double> nx, ny, qx, qy;
  for (std::size_t i = 0; i < n; ++i) (label[i] > 0 ? qx : nx).push_back(x[i]), (label[i] > 0 ? qy : ny).push_back(y[i]);
  if (!nx.empty()) p.points(nx, ny, negative_name, RGBA{37, 99, 235, 0.8}, 4.5);
  if (!qx.empty()) p.points(qx, qy, positive_name, RGBA{220, 38, 38, 0.8}, 4.5);
  static const std::vector<RGBA> ink{{17, 24, 39}, {217, 119, 6}, {124, 58, 237}, {5, 150, 105}, {219, 39, 119}, {75, 85, 99}};
  const double arrow = 0.18 * std::min(x1 - x0, y1 - y0);
  std::string sub = "training errors:";
  for (std::size_t k = 0; k < bs.size(); ++k) {
    const auto& b = bs[k];
    const RGBA col = ink[k % ink.size()];
    // Clip the line w1 x + w2 y + b = 0 to the plotted box (the core does not clip).
    std::vector<std::pair<double, double>> hits;
    const auto add = [&](double px_, double py_) {
      if (px_ >= x0 - 1e-12 && px_ <= x1 + 1e-12 && py_ >= y0 - 1e-12 && py_ <= y1 + 1e-12) hits.emplace_back(px_, py_);
    };
    if (b.w2 != 0) add(x0, -(b.w1 * x0 + b.b) / b.w2), add(x1, -(b.w1 * x1 + b.b) / b.w2);
    if (b.w1 != 0) add(-(b.w2 * y0 + b.b) / b.w1, y0), add(-(b.w2 * y1 + b.b) / b.w1, y1);
    if (hits.size() >= 2) {
      std::ranges::sort(hits);
      p.lines({hits.front().first, hits.back().first}, {hits.front().second, hits.back().second}, b.name, col, 2.2);
    }
    // Unit normal from the boundary point nearest the centroid.
    const double norm = std::hypot(b.w1, b.w2), ux = b.w1 / norm, uy = b.w2 / norm;
    const double t = (b.w1 * cx + b.w2 * cy + b.b) / norm;
    const double fx = cx - t * ux, fy = cy - t * uy;
    if (fx >= x0 && fx <= x1 && fy >= y0 && fy <= y1) p.arrows({fx}, {fy}, {arrow * ux}, {arrow * uy}, 0.25, col, 2.2);
    std::size_t errors = 0;
    for (std::size_t i = 0; i < n; ++i) errors += (b.w1 * x[i] + b.w2 * y[i] + b.b > 0 ? 1 : -1) != label[i];
    sub += std::format("{} {} {}", k ? "," : "", b.name, errors);
  }
  p.x_limits(x0, x1).y_limits(y0, y1).aspect(1.0).title("Linear boundaries and normal vectors").subtitle(sub).x_label(x_label).y_label(y_label);
  return p;
}

RPlot plot_linear_weights(const std::vector<std::string>& names, const std::vector<LinearWeights>& models, bool normalize) {
  if (models.empty() || models.size() > 6) throw std::invalid_argument("plot_linear_weights: give 1 to 6 models");
  const std::size_t p = names.size();
  std::vector<std::vector<double>> w;
  for (const auto& m : models) {
    if (m.values.size() != p) throw std::invalid_argument("plot_linear_weights: one weight per predictor");
    double norm = 0;
    for (double v : m.values) norm += v * v;
    norm = std::sqrt(norm);
    if (normalize && norm == 0) throw std::invalid_argument("plot_linear_weights: zero weight vector");
    std::vector<double> v = m.values;
    if (normalize)
      for (double& e : v) e /= norm;
    w.push_back(std::move(v));
  }
  const auto& pal = graphics::class_palette();
  auto plot = RPlot::create();
  const double band = 0.8 / static_cast<double>(models.size());
  // Predictor j occupies the band around y = p − 1 − j (first predictor at the top).
  for (std::size_t m = 0; m < models.size(); ++m)
    for (std::size_t j = 0; j < p; ++j) {
      const double yc = static_cast<double>(p - 1 - j) + 0.4 - band * (static_cast<double>(m) + 0.5);
      plot.polygon({0, w[m][j], w[m][j], 0}, {yc - 0.42 * band, yc - 0.42 * band, yc + 0.42 * band, yc + 0.42 * band}, pal[m], true);
    }
  std::vector<std::string> legend_names;
  std::vector<RGBA> legend_cols;
  for (std::size_t m = 0; m < models.size(); ++m) legend_names.push_back(models[m].name), legend_cols.push_back(pal[m]);
  plot.legend(legend_names, legend_cols);
  plot.abline_v(0.0, kInk, 1.0);
  std::vector<double> at;
  for (std::size_t j = 0; j < p; ++j) at.push_back(static_cast<double>(p - 1 - j));
  plot.y_ticks(at, names).y_limits(-0.6, static_cast<double>(p) - 0.4 + 0.25 * static_cast<double>(models.size()));
  std::string sub = normalize ? "unit-length weights" : "weights";
  if (normalize && models.size() > 1) {
    sub += std::format("; cosine with {}:", models[0].name);
    for (std::size_t m = 1; m < models.size(); ++m) {
      double dot = 0;
      for (std::size_t j = 0; j < p; ++j) dot += w[0][j] * w[m][j];
      sub += std::format("{} {} {}", m > 1 ? "," : "", models[m].name, graphics::format_value(dot, 3));
    }
  }
  plot.title("Weight vectors").subtitle(sub).x_label(normalize ? "weight / |w|" : "weight").y_label("");
  fit_row_labels(plot, names, true);
  return plot;
}

RLayout plot_online_learning(const std::vector<char>& mistake, const std::vector<std::vector<double>>& w, const OnlineLearningOptions& o) {
  const std::size_t n = mistake.size();
  if (n == 0 || w.size() != n) throw std::invalid_argument("plot_online_learning: one weight vector per example");
  const std::size_t p = w[0].size();
  if (p == 0) throw std::invalid_argument("plot_online_learning: empty weight vectors");
  for (const auto& v : w)
    if (v.size() != p) throw std::invalid_argument("plot_online_learning: ragged weight vectors");
  std::vector<std::string> names = o.weight_names;
  if (names.empty())
    for (std::size_t j = 0; j < p; ++j) names.push_back(std::format("w{}", j + 1));
  if (names.size() != p) throw std::invalid_argument("plot_online_learning: one name per weight");
  // Examples to draw: a uniform stride, always including the first and last.
  const std::size_t stride = o.max_points && n > o.max_points ? (n + o.max_points - 1) / o.max_points : 1;
  std::vector<std::size_t> keep;
  for (std::size_t t = 0; t < n; t += stride) keep.push_back(t);
  if (keep.back() != n - 1) keep.push_back(n - 1);
  std::vector<double> cum(n);
  std::size_t total = 0, last = 0;
  for (std::size_t t = 0; t < n; ++t) {
    if (mistake[t]) ++total, last = t + 1;
    cum[t] = static_cast<double>(total);
  }
  const auto& fin = w.back();
  double fin_norm = 0;
  for (double v : fin) fin_norm += v * v;
  fin_norm = std::sqrt(fin_norm);
  std::vector<double> xs, ms, cosv;
  std::vector<std::vector<double>> ws(p);
  for (std::size_t t : keep) {
    xs.push_back(static_cast<double>(t + 1));
    ms.push_back(cum[t]);
    double dot = 0, nn = 0;
    for (std::size_t j = 0; j < p; ++j) dot += w[t][j] * fin[j], nn += w[t][j] * w[t][j], ws[j].push_back(w[t][j]);
    cosv.push_back(nn > 0 && fin_norm > 0 ? dot / (std::sqrt(nn) * fin_norm) : 0.0);
  }
  auto a = RPlot::create();
  a.steps(xs, ms, "", kInk, 2.0).title("Cumulative mistakes").x_label("examples seen").y_label("mistakes");
  std::string sub = std::format("{} mistakes; last at example {}", total, last);
  if (o.examples_per_epoch > 0)
    sub += std::format(" (epoch {})", last == 0 ? 0 : (last - 1) / o.examples_per_epoch + 1);
  a.subtitle(sub);
  const auto& pal = graphics::class_palette();
  auto b = RPlot::create();
  for (std::size_t j = 0; j < p; ++j) b.lines(xs, ws[j], names[j], pal[j % pal.size()], 1.8);
  b.abline_h(0.0, kGrey, 1.0).title("Weights").subtitle(std::format("final norm {}", graphics::format_value(fin_norm, 4)))
      .x_label("examples seen").y_label("weight");
  // First example from which the direction stays within 0.99 of the final one.
  std::size_t settle = n;
  for (std::size_t t = n; t-- > 0;) {
    double dot = 0, nn = 0;
    for (std::size_t j = 0; j < p; ++j) dot += w[t][j] * fin[j], nn += w[t][j] * w[t][j];
    if (!(nn > 0 && fin_norm > 0 && dot / (std::sqrt(nn) * fin_norm) >= 0.99)) break;
    settle = t + 1;
  }
  auto c = RPlot::create();
  c.lines(xs, cosv, RGBA{220, 38, 38}, 2.0).abline_h(0.99, kGrey, 1.0).y_limits(-1.05, 1.05).title("Direction against the final weights")
      .subtitle(settle <= n ? std::format("cosine ≥ 0.99 from example {} on", settle) : std::string("cosine never stays ≥ 0.99"))
      .x_label("examples seen").y_label("cosine");
  auto layout = RLayout::create(1, 3);
  layout.add(a).add(b).add(c).size(1500, 460).fit_panels();
  return layout;
}

} // namespace datamunge::stats
