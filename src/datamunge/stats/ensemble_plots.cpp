/// @file ensemble_plots.cpp
/// @brief Tree-ensemble plots.

#include <datamunge/stats/ensemble_plots.hpp>
#include <datamunge/plot/heatmap.hpp>

#include <datamunge/plot/palette.hpp>
#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/tree_diagram.hpp>
#include <datamunge/stats/mds.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using graphics::RLayout;
using namespace plot_detail;

RPlot plot_error_path(const std::vector<std::vector<double>>& curves, const std::vector<std::string>& names, const ErrorPathOptions& o) {
  if (curves.empty()) throw std::invalid_argument("plot_error_path: need at least one curve");
  if (names.size() != curves.size()) throw std::invalid_argument("plot_error_path: need one name per curve");
  const double shift = o.zero_based ? 0.0 : 1.0;
  const auto& first = curves[0];
  std::size_t last = first.size();
  while (last > 0 && !std::isfinite(first[last - 1])) --last;
  if (last == 0) throw std::invalid_argument("plot_error_path: the first curve has no finite value");
  const double final_value = first[last - 1];
  auto p = RPlot::create();
  double hi = final_value, lo = final_value, xmax = 0;
  const auto& pal = graphics::class_palette();
  for (std::size_t j = 0; j < curves.size(); ++j) {
    std::vector<double> x, y;
    for (std::size_t t = 0; t < curves[j].size(); ++t)
      if (std::isfinite(curves[j][t])) {
        x.push_back(static_cast<double>(t) + shift), y.push_back(curves[j][t]);
        hi = std::max(hi, curves[j][t]), lo = std::min(lo, curves[j][t]);
      }
    if (x.empty()) continue;
    xmax = std::max(xmax, x.back());
    const RGBA colour = j == 0 ? kInk : pal[(j - 1) % pal.size()];
    p.lines(x, y, names[j], colour, j == 0 ? 2.4 : 1.5);
  }
  const double x0 = shift;
  p.lines({x0, xmax}, {final_value, final_value}, kGrey, 0.9);
  std::string sub = "final " + graphics::tree_diagram_number(final_value, 3);
  if (o.tolerance > 0) {
    std::size_t settle = last - 1;
    while (settle > 0 && (!std::isfinite(first[settle - 1]) || std::abs(first[settle - 1] - final_value) <= o.tolerance)) --settle;
    const double xs = static_cast<double>(settle) + shift;
    p.lines({xs, xs}, {lo, hi}, kBlue, 1.0);
    sub += std::format("; within ±{} from {} trees on", graphics::tree_diagram_number(o.tolerance, 3), xs);
  }
  const double span = std::max(hi - lo, 1e-9);
  // Headroom for the legend when there are several curves.
  p.y_limits(std::max(0.0, lo - 0.05 * span), hi + (curves.size() > 1 ? 0.3 : 0.08) * span).x_limits(x0, std::max(xmax, x0 + 1));
  p.title(o.title).subtitle(sub).x_label(o.x_label).y_label(o.y_label);
  return p;
}

linalg::DenseMatrix<double> forest_proximity(const std::vector<std::vector<std::size_t>>& leaves, const std::vector<std::vector<int>>& in_bag,
                                             bool oob_only) {
  if (leaves.empty() || leaves[0].empty()) throw std::invalid_argument("forest_proximity: need at least one tree and one row");
  const std::size_t T = leaves.size(), n = leaves[0].size();
  for (const auto& l : leaves)
    if (l.size() != n) throw std::invalid_argument("forest_proximity: every tree needs one leaf per row");
  if (oob_only && in_bag.size() != T) throw std::invalid_argument("forest_proximity: oob_only needs in-bag counts for every tree");
  for (const auto& b : in_bag)
    if (b.size() != n) throw std::invalid_argument("forest_proximity: every tree needs one in-bag count per row");
  linalg::DenseMatrix<double> same(n, n, 0.0), both(n, n, 0.0);
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t i = 0; i < n; ++i) {
      if (oob_only && in_bag[t][i] != 0) continue;
      for (std::size_t j = i + 1; j < n; ++j) {
        if (oob_only && in_bag[t][j] != 0) continue;
        both(i, j) += 1;
        if (leaves[t][i] == leaves[t][j]) same(i, j) += 1;
      }
    }
  linalg::DenseMatrix<double> p(n, n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    p(i, i) = 1.0;
    for (std::size_t j = i + 1; j < n; ++j) p(i, j) = p(j, i) = both(i, j) > 0 ? same(i, j) / both(i, j) : 0.0;
  }
  return p;
}

namespace {
double median_of(std::vector<double> v) {
  std::ranges::sort(v);
  const std::size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}
} // namespace

std::vector<double> forest_outlyingness(const linalg::DenseMatrix<double>& p, const std::vector<std::string>& labels) {
  const std::size_t n = labels.size();
  if (p.rows() != n || p.cols() != n) throw std::invalid_argument("forest_outlyingness: proximity must be n x n for n labels");
  std::vector<double> raw(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0;
    for (std::size_t j = 0; j < n; ++j)
      if (j != i && labels[j] == labels[i]) s += p(i, j) * p(i, j);
    raw[i] = s > 0 ? static_cast<double>(n) / s : std::numeric_limits<double>::infinity();
  }
  std::map<std::string, std::vector<double>> by;
  for (std::size_t i = 0; i < n; ++i)
    if (std::isfinite(raw[i])) by[labels[i]].push_back(raw[i]);
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& v = by[labels[i]];
    if (v.empty() || !std::isfinite(raw[i])) {
      out[i] = std::numeric_limits<double>::infinity();
      continue;
    }
    const double med = median_of(v);
    std::vector<double> dev;
    for (double x : v) dev.push_back(std::abs(x - med));
    const double mad = median_of(dev);
    out[i] = mad > 0 ? (raw[i] - med) / mad : raw[i] - med;
  }
  return out;
}

graphics::RLayout plot_forest_proximity(const linalg::DenseMatrix<double>& p, const std::vector<std::string>& labels,
                                        const std::vector<std::string>& row_names, std::size_t label_top) {
  const std::size_t n = labels.size();
  if (n < 3) throw std::invalid_argument("plot_forest_proximity: need at least three rows");
  if (p.rows() != n || p.cols() != n) throw std::invalid_argument("plot_forest_proximity: proximity must be n x n for n labels");
  if (!row_names.empty() && row_names.size() != n) throw std::invalid_argument("plot_forest_proximity: need one row name per row");
  linalg::DenseMatrix<double> d(n, n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) d(i, j) = i == j ? 0.0 : 1.0 - 0.5 * (p(i, j) + p(j, i));
  const auto mds = MDS::from_distances(d, 2);
  const auto& e = mds.embedding();
  const auto levels = sorted_levels(labels);
  const auto& pal = graphics::class_palette();
  const auto outl = forest_outlyingness(p, labels);
  auto map = RPlot::create(), out = RPlot::create();
  for (std::size_t k = 0; k < levels.size(); ++k) {
    std::vector<double> x, y, xo, yo;
    for (std::size_t i = 0; i < n; ++i)
      if (labels[i] == levels[k]) {
        x.push_back(e(i, 0)), y.push_back(e(i, 1));
        xo.push_back(static_cast<double>(i + 1)), yo.push_back(std::isfinite(outl[i]) ? outl[i] : kNaN);
      }
    RGBA c = pal[k % pal.size()];
    c.alpha = 0.75;
    map.points(x, y, levels[k], c, 4.5);
    out.points(xo, yo, levels[k], c, 4.5);
  }
  const auto& ev = mds.eigenvalues();
  double pos = 0;
  for (double v : ev) pos += std::max(0.0, v);
  const double share1 = pos > 0 ? std::max(0.0, ev[0]) / pos : kNaN, share2 = pos > 0 ? std::max(0.0, ev[1]) / pos : kNaN;
  map.title("Proximity map").subtitle("classical MDS of 1 - proximity")
      .x_label(std::format("Dimension 1 ({:.0f}%)", 100 * share1)).y_label(std::format("Dimension 2 ({:.0f}%)", 100 * share2));
  // Headroom for the legend.
  {
    double lo = 1e300, hi = -1e300;
    for (std::size_t i = 0; i < n; ++i) lo = std::min(lo, e(i, 1)), hi = std::max(hi, e(i, 1));
    map.y_limits(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo));
  }
  // Outlyingness: label the most outlying rows.
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::ranges::sort(order, [&](auto a, auto b) { return outl[a] > outl[b]; });
  double top = 0, bottom = 0;
  for (double v : outl)
    if (std::isfinite(v)) top = std::max(top, v), bottom = std::min(bottom, v);
  std::vector<double> lx, ly;
  std::vector<std::string> lt;
  for (std::size_t r = 0; r < std::min(label_top, n); ++r) {
    const std::size_t i = order[r];
    if (!std::isfinite(outl[i])) continue;
    lx.push_back(static_cast<double>(i + 1) + 0.03 * static_cast<double>(n)), ly.push_back(outl[i]);
    lt.push_back(row_names.empty() ? std::format("{}", i + 1) : row_names[i]);
  }
  spread_labels(lx, ly, 0.06 * static_cast<double>(n), 0.045 * (top - bottom));
  for (std::size_t k = 0; k < lx.size(); ++k) out.text(lx[k], ly[k], lt[k], kInk, 11, 0.0);
  out.lines({0.0, static_cast<double>(n + 1)}, {10.0, 10.0}, kGrey, 0.9);
  out.title("Outlier measure").subtitle("within-class, standardised by median and MAD; grey line at 10")
      .x_label("Row").y_label("Outlyingness").x_limits(0, static_cast<double>(n) * 1.08 + 1)
      .y_limits(std::min(bottom, 0.0) - 0.05 * (top - bottom), std::max(top, 10.0) * 1.3);
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(map).add(out).size(1150, 480).fit_panels();
  return layout;
}

RLayout plot_prediction_intervals(const std::vector<double>& truth, const std::vector<double>& prediction, const std::vector<IntervalSet>& sets,
                                  const PredictionIntervalOptions& o) {
  if (sets.empty() || sets.size() > 4) throw std::invalid_argument("plot_prediction_intervals: need one to four interval sets");
  const std::size_t n = truth.size();
  if (prediction.size() != n) throw std::invalid_argument("plot_prediction_intervals: prediction and truth lengths differ");
  for (const auto& s : sets)
    if (s.lower.size() != n || s.upper.size() != n) throw std::invalid_argument("plot_prediction_intervals: interval lengths must match truth");
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::ranges::sort(order, [&](auto a, auto b) { return prediction[a] < prediction[b]; });
  double lo = 1e300, hi = -1e300;
  for (std::size_t i = 0; i < n; ++i) {
    lo = std::min({lo, truth[i], prediction[i]}), hi = std::max({hi, truth[i], prediction[i]});
    for (const auto& s : sets)
      if (std::isfinite(s.lower[i]) && std::isfinite(s.upper[i])) lo = std::min(lo, s.lower[i]), hi = std::max(hi, s.upper[i]);
  }
  const double span = std::max(hi - lo, 1e-9);
  auto layout = RLayout::create(1, sets.size());
  const RGBA band{148, 163, 184, 0.75}, inside{37, 99, 235, 0.85}, outside{220, 38, 38, 0.95};
  for (const auto& s : sets) {
    auto p = RPlot::create();
    std::vector<double> ix, iy, ox, oy, tx, ty;
    std::size_t covered = 0, counted = 0;
    double width = 0;
    for (std::size_t r = 0; r < n; ++r) {
      const std::size_t i = order[r];
      const double x = static_cast<double>(r + 1);
      if (!std::isfinite(s.lower[i]) || !std::isfinite(s.upper[i])) continue;
      ++counted;
      width += s.upper[i] - s.lower[i];
      p.lines({x, x}, {s.lower[i], s.upper[i]}, band, 3.0);
      tx.push_back(x), ty.push_back(prediction[i]);
      const bool in = truth[i] >= s.lower[i] && truth[i] <= s.upper[i];
      covered += in;
      (in ? ix : ox).push_back(x);
      (in ? iy : oy).push_back(truth[i]);
    }
    p.points(tx, ty, "prediction", kInk, 2.5);
    if (!ix.empty()) p.points(ix, iy, "observed, inside", inside, 4.5);
    if (!ox.empty()) p.points(ox, oy, "observed, outside", outside, 5.0);
    const double cov = counted ? static_cast<double>(covered) / static_cast<double>(counted) : kNaN;
    p.title(s.name)
        .subtitle(std::format("coverage {}/{} = {:.0f}% (nominal {:.0f}%), mean width {}", covered, counted, 100 * cov, 100 * o.nominal,
                              graphics::tree_diagram_number(counted ? width / static_cast<double>(counted) : kNaN, 3)))
        .x_label(o.x_label).y_label(o.y_label).x_limits(0, static_cast<double>(n + 1)).y_limits(lo - 0.04 * span, hi + 0.3 * span);
    layout.add(p);
  }
  layout.size(sets.size() == 1 ? 700 : 560 * sets.size(), 480).fit_panels();
  return layout;
}

std::vector<PredictorUsage> tree_usage(const std::vector<std::vector<BinaryTreeNode>>& trees, const std::vector<std::vector<std::string>>& names) {
  if (trees.empty()) throw std::invalid_argument("tree_usage: need at least one tree");
  if (names.size() != 1 && names.size() != trees.size())
    throw std::invalid_argument("tree_usage: give one names vector, or one per tree");
  std::map<std::string, std::size_t> index;
  std::vector<PredictorUsage> out;
  const auto slot = [&](const std::string& n) {
    auto [it, fresh] = index.try_emplace(n, out.size());
    if (fresh) out.push_back({.name = n});
    return it->second;
  };
  for (const auto& v : names)
    for (const auto& n : v) slot(n);
  std::vector<double> depth_sum(out.size(), 0.0);
  for (std::size_t t = 0; t < trees.size(); ++t) {
    const auto& nodes = trees[t];
    const auto& nm = names.size() == 1 ? names[0] : names[t];
    if (nodes.empty()) throw std::invalid_argument("tree_usage: empty tree");
    std::size_t tree_depth = 0;
    std::map<std::size_t, std::size_t> shallowest; // slot -> depth
    for (const auto& n : nodes) {
      tree_depth = std::max(tree_depth, n.depth);
      if (n.leaf) continue;
      if (n.feature >= nm.size() || n.left >= nodes.size() || n.right >= nodes.size())
        throw std::invalid_argument("tree_usage: feature or child index out of range");
      const std::size_t k = slot(nm[n.feature]);
      if (k >= depth_sum.size()) depth_sum.resize(k + 1, 0.0);
      ++out[k].splits;
      if (n.depth == 0) ++out[k].root_splits;
      auto [it, fresh] = shallowest.try_emplace(k, n.depth);
      if (!fresh) it->second = std::min(it->second, n.depth);
    }
    for (std::size_t k = 0; k < out.size(); ++k) {
      const auto it = shallowest.find(k);
      if (it == shallowest.end()) {
        depth_sum[k] += static_cast<double>(tree_depth);
        continue;
      }
      ++out[k].trees_used;
      depth_sum[k] += static_cast<double>(it->second);
      if (out[k].min_depth_count.size() <= it->second) out[k].min_depth_count.resize(it->second + 1, 0);
      ++out[k].min_depth_count[it->second];
    }
  }
  for (std::size_t k = 0; k < out.size(); ++k) out[k].mean_min_depth = depth_sum[k] / static_cast<double>(trees.size());
  std::ranges::stable_sort(out, [](const auto& a, const auto& b) { return a.mean_min_depth < b.mean_min_depth; });
  return out;
}

RLayout plot_tree_usage(const std::vector<PredictorUsage>& usage_in, std::size_t top) {
  if (usage_in.empty()) throw std::invalid_argument("plot_tree_usage: no predictors");
  std::vector<PredictorUsage> usage(usage_in.begin(), usage_in.begin() + static_cast<std::ptrdiff_t>(top == 0 ? usage_in.size() : std::min(top, usage_in.size())));
  const std::size_t m = usage.size();
  std::size_t max_depth = 0, max_splits = 0;
  for (const auto& u : usage) {
    max_depth = std::max(max_depth, u.min_depth_count.size());
    max_splits = std::max(max_splits, u.splits);
  }
  // Depth shades: depth 0 darkest.
  const auto shade = [&](std::size_t d) {
    const double t = max_depth > 1 ? static_cast<double>(d) / static_cast<double>(max_depth - 1) : 0.0;
    return graphics::tint(graphics::RGB{30, 64, 175}, 0.85 * t);
  };
  auto depth = RPlot::create(), count = RPlot::create();
  std::vector<std::string> labels;
  double widest = 0;
  for (std::size_t r = 0; r < m; ++r) {
    const auto& u = usage[m - 1 - r]; // first predictor at the top
    labels.push_back(u.name);
    const double y0 = static_cast<double>(r) + 0.62, y1 = static_cast<double>(r) + 1.38;
    double x = 0;
    for (std::size_t d = 0; d < u.min_depth_count.size(); ++d) {
      const double w = static_cast<double>(u.min_depth_count[d]);
      if (w > 0) depth.polygon({x, x + w, x + w, x}, {y0, y0, y1, y1}, shade(d), true);
      x += w;
    }
    widest = std::max(widest, x);
    depth.text(x + 0.01 * std::max(x, 1.0), static_cast<double>(r) + 1.0,
               std::format("mean {:.2f}", u.mean_min_depth), kInk, 11, 0.0);
    const double s = static_cast<double>(u.splits), root = static_cast<double>(u.root_splits);
    count.polygon({0, s, s, 0}, {y0, y0, y1, y1}, graphics::RGB{191, 219, 254}, true);
    if (root > 0) count.polygon({0, root, root, 0}, {y0 + 0.18, y0 + 0.18, y1 - 0.18, y1 - 0.18}, graphics::RGB{30, 64, 175}, true);
    count.text(s + 0.01 * static_cast<double>(std::max<std::size_t>(max_splits, 1)), static_cast<double>(r) + 1.0,
               std::format("{} ({} at the root)", u.splits, u.root_splits), kInk, 11, 0.0);
  }
  // Legend for depths as coloured text along the top.
  for (std::size_t d = 0; d < max_depth; ++d) {
    const double x = (static_cast<double>(d) + 0.5) * widest / static_cast<double>(max_depth);
    depth.polygon({x - 0.02 * widest, x + 0.02 * widest, x + 0.02 * widest, x - 0.02 * widest},
                  {static_cast<double>(m) + 0.75, static_cast<double>(m) + 0.75, static_cast<double>(m) + 1.05, static_cast<double>(m) + 1.05}, shade(d), true);
    depth.text(x + 0.03 * widest, static_cast<double>(m) + 0.9, std::format("{}", d), kInk, 10, 0.0);
  }
  depth.title("Minimal depth").subtitle("trees by the depth of the predictor's first split (key: depth)")
      .x_label("Trees using the predictor").y_label("").x_limits(0, widest * 1.32).y_limits(0.4, static_cast<double>(m) + 1.3);
  std::vector<double> rows_at(m);
  for (std::size_t r = 0; r < m; ++r) rows_at[r] = static_cast<double>(r) + 1.0;
  depth.y_ticks(rows_at, labels);
  fit_row_labels(depth, labels, true);
  count.title("Split counts").subtitle("all splits; dark bar: root splits")
      .x_label("Splits").y_label("").x_limits(0, static_cast<double>(max_splits) * 1.55).y_limits(0.4, static_cast<double>(m) + 0.6);
  count.y_ticks(rows_at, labels);
  fit_row_labels(count, labels, true);
  auto layout = RLayout::create(1, 2);
  layout.add(depth).add(count).size(1150, std::max<std::size_t>(360, 120 + 52 * m)).fit_panels();
  return layout;
}

EarlyStopping early_stopping(const std::vector<double>& v, std::size_t patience, double min_delta) {
  if (v.empty()) throw std::invalid_argument("early_stopping: empty validation curve");
  if (patience == 0) throw std::invalid_argument("early_stopping: patience must be at least 1");
  if (!(min_delta >= 0)) throw std::invalid_argument("early_stopping: min_delta must be non-negative");
  for (double x : v)
    if (!std::isfinite(x)) throw std::invalid_argument("early_stopping: losses must be finite");
  EarlyStopping e{.best = 0, .stop = v.size() - 1, .best_value = v[0], .triggered = false};
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (v[i] < e.best_value - min_delta) {
      e.best = i, e.best_value = v[i];
    } else if (i - e.best >= patience) {
      e.stop = i, e.triggered = true;
      break;
    }
  }
  return e;
}

RPlot plot_boosting_curves(const std::vector<double>& training, const std::vector<double>& validation, const BoostingCurveOptions& o) {
  if (training.empty() || training.size() != validation.size())
    throw std::invalid_argument("plot_boosting_curves: need equal, non-empty training and validation curves");
  const std::size_t n = validation.size();
  const double shift = o.zero_based ? 0.0 : 1.0;
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<double>(i) + shift;
  const auto e = early_stopping(validation, o.patience == 0 ? n : o.patience, o.min_delta);
  double lo = 1e300, hi = -1e300;
  for (std::size_t i = 0; i < n; ++i)
    lo = std::min({lo, training[i], validation[i]}), hi = std::max({hi, training[i], validation[i]});
  const double span = std::max(hi - lo, 1e-9), top = hi + 0.25 * span, bottom = std::min(0.0, lo - 0.04 * span);
  auto p = RPlot::create();
  p.lines(x, training, "training", kBlue, 2.2).lines(x, validation, "validation", kRed, 2.2);
  const double xb = x[e.best];
  const RGBA green{22, 163, 74};
  p.lines({xb, xb}, {bottom, hi + 0.05 * span}, green, 1.4).points({xb}, {e.best_value}, green, 6.0);
  std::string sub = std::format("best validation {} at round {}", graphics::tree_diagram_number(e.best_value, 3), xb);
  if (o.patience > 0) {
    if (e.triggered) {
      const double xs = x[e.stop];
      p.lines({xs, xs}, {bottom, hi + 0.05 * span}, kGrey, 1.2);
      sub += std::format("; patience {} stops at round {}", o.patience, xs);
    } else {
      sub += std::format("; patience {} never triggers", o.patience);
    }
  }
  p.title(o.title).subtitle(sub).x_label("Boosting round").y_label(o.metric).x_limits(x.front(), std::max(x.back(), x.front() + 1)).y_limits(bottom, top);
  return p;
}

RLayout plot_staged_fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& grid,
                        const std::vector<StagedFit>& stages, const StagedFitOptions& o) {
  if (x.size() != y.size() || x.empty()) throw std::invalid_argument("plot_staged_fit: need equal, non-empty x and y");
  if (grid.size() < 2) throw std::invalid_argument("plot_staged_fit: need at least two grid points");
  for (std::size_t g = 1; g < grid.size(); ++g)
    if (!(grid[g] > grid[g - 1])) throw std::invalid_argument("plot_staged_fit: grid must be increasing");
  if (stages.empty() || stages.size() > 9) throw std::invalid_argument("plot_staged_fit: need one to nine stages");
  for (const auto& s : stages)
    if (s.fit.size() != grid.size()) throw std::invalid_argument("plot_staged_fit: each fit needs one value per grid point");
  const auto at = [&](const std::vector<double>& f, double v) {
    if (v <= grid.front()) return f.front();
    if (v >= grid.back()) return f.back();
    const auto k = static_cast<std::size_t>(std::upper_bound(grid.begin(), grid.end(), v) - grid.begin());
    const double t = (v - grid[k - 1]) / (grid[k] - grid[k - 1]);
    return f[k - 1] + t * (f[k] - f[k - 1]);
  };
  double lo = 1e300, hi = -1e300;
  for (double v : y) lo = std::min(lo, v), hi = std::max(hi, v);
  for (const auto& s : stages)
    for (double v : s.fit)
      if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
  const double span = std::max(hi - lo, 1e-9);
  const std::size_t cols = o.columns > 0 ? o.columns : std::min<std::size_t>(3, stages.size());
  const std::size_t rows = (stages.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t k = 0; k < stages.size(); ++k) {
    auto p = RPlot::create();
    p.points(x, y, RGBA{148, 163, 184, 0.7}, 3.5);
    if (k > 0) p.lines(grid, stages[k - 1].fit, RGBA{96, 165, 250, 0.45}, 1.6);
    p.lines(grid, stages[k].fit, kBlue, 2.4);
    double sse = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double r = y[i] - at(stages[k].fit, x[i]);
      sse += r * r;
    }
    p.title(stages[k].label).subtitle("RMSE " + graphics::tree_diagram_number(std::sqrt(sse / static_cast<double>(x.size())), 3))
        .x_label(o.x_label).y_label(o.y_label).y_limits(lo - 0.05 * span, hi + 0.08 * span);
    layout.add(p);
  }
  layout.size(380 * cols, 330 * rows + 20).fit_panels();
  return layout;
}

BoostingWeights boosting_weights(const std::vector<int>& y, const std::vector<std::vector<int>>& weak, const std::vector<double>& alpha) {
  if (weak.size() != alpha.size()) throw std::invalid_argument("boosting_weights: need one vote weight per round");
  const std::size_t n = y.size(), T = weak.size();
  if (n == 0) throw std::invalid_argument("boosting_weights: need at least one row");
  for (int v : y)
    if (v != 1 && v != -1) throw std::invalid_argument("boosting_weights: labels must be +1 or -1");
  for (const auto& h : weak) {
    if (h.size() != n) throw std::invalid_argument("boosting_weights: each round needs one prediction per row");
    for (int v : h)
      if (v != 1 && v != -1) throw std::invalid_argument("boosting_weights: predictions must be +1 or -1");
  }
  BoostingWeights out;
  out.alpha = alpha;
  std::vector<double> d(n, 1.0 / static_cast<double>(n)), vote(n, 0.0);
  double alpha_sum = 0;
  out.weights.push_back(d);
  for (std::size_t t = 0; t < T; ++t) {
    double err = 0;
    for (std::size_t i = 0; i < n; ++i)
      if (weak[t][i] != y[i]) err += d[i];
    out.weak_error.push_back(err);
    double z = 0;
    for (std::size_t i = 0; i < n; ++i) {
      d[i] *= std::exp(-alpha[t] * y[i] * weak[t][i]);
      z += d[i];
    }
    for (double& v : d) v /= z;
    out.weights.push_back(d);
    alpha_sum += alpha[t];
    std::vector<double> m(n);
    for (std::size_t i = 0; i < n; ++i) {
      vote[i] += alpha[t] * weak[t][i];
      m[i] = alpha_sum != 0 ? y[i] * vote[i] / alpha_sum : 0.0;
    }
    out.margins.push_back(std::move(m));
  }
  return out;
}

RLayout plot_boosting_weights(const BoostingWeights& w, const std::vector<std::size_t>& margin_rounds_in, std::size_t highlight) {
  const std::size_t T = w.alpha.size();
  if (T == 0 || w.weights.size() != T + 1 || w.margins.size() != T) throw std::invalid_argument("plot_boosting_weights: need at least one round");
  const std::size_t n = w.weights[0].size();
  std::vector<std::size_t> margin_rounds = margin_rounds_in;
  if (margin_rounds.empty()) {
    for (std::size_t r : {5uz, 50uz})
      if (r < T) margin_rounds.push_back(r);
    margin_rounds.push_back(T);
  }
  for (auto r : margin_rounds)
    if (r == 0 || r > T) throw std::invalid_argument("plot_boosting_weights: margin rounds must lie in 1..T");
  // Panel 1: weight quantiles of n*D_t on log10.
  auto wp = RPlot::create();
  std::vector<double> rounds(T + 1), med, q90, mx;
  std::vector<double> total(n, 0.0);
  for (std::size_t t = 0; t <= T; ++t) {
    rounds[t] = static_cast<double>(t);
    std::vector<double> v = w.weights[t];
    for (std::size_t i = 0; i < n; ++i) total[i] += v[i];
    for (double& x : v) x = std::log10(std::max(x * static_cast<double>(n), 1e-300));
    std::ranges::sort(v);
    med.push_back(v[n / 2]), q90.push_back(v[std::min(n - 1, static_cast<std::size_t>(0.9 * static_cast<double>(n)))]), mx.push_back(v.back());
  }
  wp.lines(rounds, med, "median", kGrey, 1.8).lines(rounds, q90, "90th percentile", kBlue, 1.8).lines(rounds, mx, "maximum", kInk, 1.8);
  std::vector<std::size_t> heavy(n);
  for (std::size_t i = 0; i < n; ++i) heavy[i] = i;
  std::ranges::sort(heavy, [&](auto a, auto b) { return total[a] > total[b]; });
  const auto& pal = graphics::class_palette();
  double lo = 0, hi = 0;
  for (std::size_t t = 0; t <= T; ++t) lo = std::min(lo, med[t]), hi = std::max(hi, mx[t]);
  for (std::size_t k = 0; k < std::min(highlight, n); ++k) {
    std::vector<double> v;
    for (std::size_t t = 0; t <= T; ++t) v.push_back(std::log10(std::max(w.weights[t][heavy[k]] * static_cast<double>(n), 1e-300)));
    for (double x : v) lo = std::min(lo, x);
    RGBA c = pal[(k + 1) % pal.size()];
    c.alpha = 0.6;
    wp.lines(rounds, v, c, 1.0);
  }
  const double span = std::max(hi - lo, 1e-9);
  std::string traced;
  for (std::size_t k = 0; k < std::min(highlight, n); ++k) traced += (k ? ", " : "") + std::format("{}", heavy[k] + 1);
  wp.title("Observation weights")
      .subtitle(traced.empty() ? std::string("log10 of n x weight; 0 is the uniform weight 1/n")
                               : std::format("log10 of n x weight (0 = uniform); thin lines: rows {}", traced))
      .x_label("Round").y_label("log10(n x weight)").y_limits(lo - 0.05 * span, hi + 0.45 * span).x_limits(0, static_cast<double>(T));
  // Panel 2: alphas.
  auto ap = RPlot::create();
  std::vector<double> rx(T);
  double amax = 0;
  for (std::size_t t = 0; t < T; ++t) rx[t] = static_cast<double>(t + 1), amax = std::max(amax, w.alpha[t]);
  ap.lines(rx, w.alpha, kBlue, 1.0).points(rx, w.alpha, RGBA{37, 99, 235, 0.7}, 2.5);
  double asum = 0;
  for (double a : w.alpha) asum += a;
  ap.title("Vote weights").subtitle(std::format("alpha_t; first {:.3f}, mean {:.3f}", w.alpha[0], asum / static_cast<double>(T)))
      .x_label("Round").y_label("alpha").y_limits(0, amax * 1.12).x_limits(0, static_cast<double>(T) + 1);
  // Panel 3: margin CDFs.
  auto mp = RPlot::create();
  for (std::size_t k = 0; k < margin_rounds.size(); ++k) {
    std::vector<double> m = w.margins[margin_rounds[k] - 1];
    std::ranges::sort(m);
    std::vector<double> sx{-1.0}, sy{0.0};
    for (std::size_t i = 0; i < n; ++i) {
      sx.push_back(m[i]), sy.push_back(static_cast<double>(i) / static_cast<double>(n));
      sx.push_back(m[i]), sy.push_back(static_cast<double>(i + 1) / static_cast<double>(n));
    }
    sx.push_back(1.0), sy.push_back(1.0);
    const RGBA c = k + 1 == margin_rounds.size() ? kInk : pal[k % pal.size()];
    mp.lines(sx, sy, std::format("after {} rounds", margin_rounds[k]), c, 1.8);
  }
  mp.lines({0, 0}, {0, 1}, kGrey, 0.9);
  mp.title("Training margins").subtitle("cumulative distribution; left of 0 is misclassified")
      .x_label("normalised margin").y_label("fraction of rows").x_limits(-1, 1).y_limits(0, 1.3);
  auto layout = RLayout::create(1, 3);
  layout.add(wp).add(ap).add(mp).size(1500, 480).fit_panels();
  return layout;
}

namespace {
std::vector<double> average_ranks(const std::vector<double>& v) {
  const std::size_t n = v.size();
  std::vector<std::size_t> o(n);
  for (std::size_t i = 0; i < n; ++i) o[i] = i;
  std::ranges::sort(o, [&](auto a, auto b) { return v[a] < v[b]; });
  std::vector<double> r(n);
  for (std::size_t i = 0; i < n;) {
    std::size_t j = i;
    while (j + 1 < n && v[o[j + 1]] == v[o[i]]) ++j;
    for (std::size_t k = i; k <= j; ++k) r[o[k]] = 0.5 * static_cast<double>(i + j) + 1.0;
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
  return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : kNaN;
}
} // namespace

RLayout plot_importance_comparison(const std::vector<std::string>& names, const std::vector<ImportanceMeasure>& measures) {
  if (measures.size() < 2 || measures.size() > 6) throw std::invalid_argument("plot_importance_comparison: need two to six measures");
  const std::size_t p = names.size();
  if (p == 0) throw std::invalid_argument("plot_importance_comparison: need at least one predictor");
  for (const auto& m : measures)
    if (m.values.size() != p || (!m.error.empty() && m.error.size() != p))
      throw std::invalid_argument("plot_importance_comparison: each measure needs one value per predictor");
  std::vector<std::size_t> order(p);
  for (std::size_t i = 0; i < p; ++i) order[i] = i;
  std::ranges::stable_sort(order, [&](auto a, auto b) { return measures[0].values[a] > measures[0].values[b]; });
  const auto r0 = average_ranks(measures[0].values);
  std::vector<std::string> labels(p);
  std::vector<double> at(p);
  for (std::size_t r = 0; r < p; ++r) labels[r] = names[order[p - 1 - r]], at[r] = static_cast<double>(r);
  const auto& pal = graphics::class_palette();
  auto layout = RLayout::create(1, measures.size());
  for (std::size_t k = 0; k < measures.size(); ++k) {
    const auto& m = measures[k];
    double top = 0;
    for (std::size_t j = 0; j < p; ++j) top = std::max(top, m.values[j] + (m.error.empty() ? 0.0 : m.error[j]));
    if (!(top > 0)) top = 1;
    double bottom = 0;
    for (std::size_t j = 0; j < p; ++j) bottom = std::min(bottom, (m.values[j] - (m.error.empty() ? 0.0 : m.error[j])) / top);
    auto plot = RPlot::create();
    const RGBA colour = pal[k % pal.size()];
    for (std::size_t r = 0; r < p; ++r) {
      const std::size_t j = order[p - 1 - r];
      const double v = m.values[j] / top, y = static_cast<double>(r);
      plot.polygon({0, v, v, 0}, {y - 0.32, y - 0.32, y + 0.32, y + 0.32}, colour, true);
      if (!m.error.empty() && m.error[j] > 0) {
        const double e = m.error[j] / top;
        plot.lines({v - e, v + e}, {y, y}, kInk, 1.4);
      }
    }
    plot.lines({0, 0}, {-0.6, static_cast<double>(p) - 0.4}, kGrey, 1.0);
    const std::string sub = k == 0 ? std::string("order of the other panels")
                                   : std::format("Spearman with {}: {}", measures[0].name,
                                                 graphics::tree_diagram_number(pearson(r0, average_ranks(m.values)), 3));
    plot.title(m.name).subtitle(sub).x_label("share of largest").y_label("").x_limits(std::min(0.0, bottom - 0.05), 1.08)
        .y_limits(-0.7, static_cast<double>(p) - 0.3);
    plot.y_ticks(at, labels);
    fit_row_labels(plot, labels, true);
    layout.add(plot);
  }
  layout.size(330 * measures.size() + 80, std::max<std::size_t>(400, 170 + 40 * p)).fit_panels();
  return layout;
}

MonotoneCheck monotone_check(const PartialDependence& pd, int direction, double tolerance) {
  if (direction < -1 || direction > 1) throw std::invalid_argument("monotone_check: direction must be -1, 0 or +1");
  MonotoneCheck c{.direction = direction, .curves = pd.ice.size(), .violating = 0, .worst = 0,
                  .pd_change = pd.average.size() > 1 ? pd.average.back() - pd.average.front() : 0.0};
  for (const auto& curve : pd.ice) {
    double worst = 0;
    for (std::size_t g = 1; g < curve.size(); ++g) {
      const double step = curve[g] - curve[g - 1];
      const double against = direction > 0 ? -step : direction < 0 ? step : std::abs(step);
      worst = std::max(worst, against);
    }
    c.worst = std::max(c.worst, worst);
    if (direction != 0 && worst > tolerance) ++c.violating;
  }
  return c;
}

RLayout plot_constraint_check(const std::vector<PartialDependence>& pds, const std::vector<std::string>& names, const std::vector<int>& directions,
                              const InteractionCheck& ic) {
  if (pds.empty()) throw std::invalid_argument("plot_constraint_check: need at least one predictor");
  if (names.size() != pds.size() || directions.size() != pds.size())
    throw std::invalid_argument("plot_constraint_check: need one name and direction per partial dependence");
  const bool with_h = !ic.names.empty();
  if (with_h && (ic.h.size() != ic.names.size() || ic.allowed.size() != ic.names.size()))
    throw std::invalid_argument("plot_constraint_check: interaction matrices must match the names");
  const std::size_t panels = pds.size() + (with_h ? 1 : 0);
  if (panels > 8) throw std::invalid_argument("plot_constraint_check: at most eight panels");
  const std::size_t cols = std::min<std::size_t>(panels, 3), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t k = 0; k < pds.size(); ++k) {
    const auto& pd = pds[k];
    const auto c = monotone_check(pd, directions[k]);
    auto p = RPlot::create();
    for (const auto& curve : pd.ice) {
      double worst = 0;
      for (std::size_t g = 1; g < curve.size(); ++g) {
        const double step = curve[g] - curve[g - 1];
        worst = std::max(worst, directions[k] > 0 ? -step : directions[k] < 0 ? step : 0.0);
      }
      p.lines(pd.grid, curve, worst > 1e-9 ? RGBA{220, 38, 38, 0.7} : RGBA{148, 163, 184, 0.35}, worst > 1e-9 ? 1.3 : 0.8);
    }
    p.lines(pd.grid, pd.average, kBlue, 2.6);
    const std::string declared = directions[k] > 0 ? "increasing" : directions[k] < 0 ? "decreasing" : "unconstrained";
    const std::string sub = directions[k] == 0
                                ? std::format("PD change {:+}", std::stod(graphics::tree_diagram_number(c.pd_change, 3)))
                                : std::format("{} of {} curves {}; PD change {:+}", c.violating, c.curves, directions[k] > 0 ? "decrease" : "increase",
                                              std::stod(graphics::tree_diagram_number(c.pd_change, 3)));
    p.title(std::format("{}: {}", names[k], declared)).subtitle(sub).x_label(names[k]).y_label("Prediction");
    layout.add(p);
  }
  if (with_h) {
    auto p = RPlot::create();
    std::vector<std::string> labels;
    std::vector<double> at;
    std::vector<std::pair<std::string, std::pair<double, bool>>> pairs;
    for (std::size_t i = 0; i < ic.names.size(); ++i)
      for (std::size_t j = i + 1; j < ic.names.size(); ++j)
        pairs.push_back({ic.names[i] + " x " + ic.names[j], {ic.h[i][j], ic.allowed[i][j] != 0}});
    std::ranges::stable_sort(pairs, [](const auto& a, const auto& b) { return a.second.first < b.second.first; });
    double top = 0;
    for (const auto& q : pairs) top = std::max(top, q.second.first);
    std::size_t forbidden = 0;
    double forbidden_max = 0;
    for (std::size_t r = 0; r < pairs.size(); ++r) {
      const double v = pairs[r].second.first, y = static_cast<double>(r);
      const bool ok = pairs[r].second.second;
      if (!ok) ++forbidden, forbidden_max = std::max(forbidden_max, v);
      p.polygon({0, v, v, 0}, {y - 0.32, y - 0.32, y + 0.32, y + 0.32}, ok ? RGBA{147, 197, 253} : RGBA{220, 38, 38}, true);
      labels.push_back(pairs[r].first), at.push_back(y);
    }
    p.y_ticks(at, labels);
    fit_row_labels(p, labels, true);
    p.title("Pairwise interaction H²").subtitle(std::format("red: {} forbidden pairs, largest {}", forbidden,
                                                         forbidden_max < 1e-12 ? std::string("< 1e-12") : graphics::tree_diagram_number(forbidden_max, 3)))
        .x_label("H²").y_label("").x_limits(0, std::max(top, 1e-6) * 1.1).y_limits(-0.7, static_cast<double>(pairs.size()) - 0.3);
    layout.add(p);
  }
  layout.size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

RLayout plot_stump_shapes(const std::vector<StumpTerm>& terms, const std::vector<std::string>& names,
                          const std::vector<std::vector<double>>& X, const std::string& score_name) {
  if (terms.empty()) throw std::invalid_argument("plot_stump_shapes: no stumps");
  if (X.empty()) throw std::invalid_argument("plot_stump_shapes: no rows");
  const std::size_t p = names.size();
  for (const auto& r : X)
    if (r.size() != p) throw std::invalid_argument("plot_stump_shapes: each row needs one value per predictor");
  for (const auto& t : terms)
    if (t.feature >= p) throw std::invalid_argument("plot_stump_shapes: feature index out of range");
  std::vector<std::size_t> used;
  for (std::size_t j = 0; j < p; ++j)
    if (std::ranges::any_of(terms, [&](const StumpTerm& t) { return t.feature == j; })) used.push_back(j);
  const std::size_t cols = std::min<std::size_t>(3, used.size());
  auto layout = RLayout::create((used.size() + cols - 1) / cols, cols);
  for (std::size_t j : used) {
    const auto f = [&](double v) {
      double s = 0;
      for (const auto& t : terms)
        if (t.feature == j) s += v <= t.threshold ? t.left : t.right;
      return s;
    };
    double mean = 0, lo = INFINITY, hi = -INFINITY;
    for (const auto& r : X) mean += f(r[j]) / static_cast<double>(X.size()), lo = std::min(lo, r[j]), hi = std::max(hi, r[j]);
    std::vector<double> cuts;
    std::size_t count = 0;
    for (const auto& t : terms)
      if (t.feature == j) cuts.push_back(t.threshold), ++count;
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    const double pad = 0.05 * std::max(1e-9, hi - lo);
    const double x0 = std::min(lo, cuts.front()) - pad, x1 = std::max(hi, cuts.back()) + pad;
    // Step function: value on each interval between consecutive cuts.
    std::vector<double> sx{x0}, sy;
    std::vector<double> knots = cuts;
    sy.push_back(f(x0) - mean);
    for (double c : knots) {
      sx.push_back(c), sy.push_back(f(c) - mean);           // at and left of the cut
      sx.push_back(c), sy.push_back(f(std::nextafter(c, INFINITY)) - mean); // just right of it
    }
    sx.push_back(x1), sy.push_back(f(x1) - mean);
    const auto [mn, mx] = std::ranges::minmax(sy);
    auto plot = RPlot::create();
    plot.lines(sx, sy, kInk, 2.2).abline_h(0.0, kGrey, 1.0);
    std::vector<double> rx, ry0, ry1;
    const double h = 0.06 * std::max(1e-9, mx - mn);
    for (const auto& r : X) rx.push_back(r[j]), ry0.push_back(mn - 1.6 * h), ry1.push_back(mn - 0.6 * h);
    plot.segments(rx, ry0, rx, ry1, RGBA{75, 85, 99, 0.5}, 1.0);
    plot.x_limits(x0, x1).title(names[j]).subtitle(std::format("{} stumps; range {}", count, graphics::format_value(mx - mn, 4)))
        .x_label(names[j]).y_label(score_name);
    layout.add(plot);
  }
  layout.size(static_cast<int>(430 * cols), static_cast<int>(380 * ((used.size() + cols - 1) / cols))).fit_panels();
  return layout;
}

} // namespace datamunge::stats
