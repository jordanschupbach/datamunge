/// @file interpretation_plots.cpp
/// @brief Model-agnostic interpretation for tabular models.

#include <datamunge/stats/interpretation_plots.hpp>

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using graphics::RGBA;
using graphics::RPlot;
using Rows = std::vector<std::vector<double>>;

constexpr RGBA kPositive{220, 38, 38};
constexpr RGBA kNegative{37, 99, 235};
constexpr RGBA kInk{17, 24, 39};

/// @brief Checks that rows are nonempty and rectangular and returns the column count.
/// @param data Rows.
/// @param who Function name.
/// @return Number of columns.
/// @throws std::invalid_argument If empty or ragged.
std::size_t columns(const Rows& data, const char* who) {
  if (data.empty() || data[0].empty()) throw std::invalid_argument(std::string(who) + ": need nonempty rows");
  for (const auto& r : data)
    if (r.size() != data[0].size()) throw std::invalid_argument(std::string(who) + ": ragged rows");
  return data[0].size();
}

/// @brief Predicts and checks the output length.
/// @param predict Model.
/// @param rows Rows.
/// @return One prediction per row.
/// @throws std::runtime_error If the model returns the wrong number of values.
std::vector<double> run(const RowPredictor& predict, const Rows& rows) {
  auto out = predict(rows);
  if (out.size() != rows.size()) throw std::runtime_error("model returned the wrong number of predictions");
  return out;
}

/// @brief Mean of a vector.
/// @param v Values.
/// @return The mean (0 when empty).
double mean_of(const std::vector<double>& v) {
  return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

/// @brief Type-7 quantile of sorted values.
/// @param s Sorted values.
/// @param p Probability.
/// @return The quantile.
double quantile_sorted(const std::vector<double>& s, double p) {
  const double h = p * static_cast<double>(s.size() - 1);
  const auto   k = static_cast<std::size_t>(h);
  return k + 1 < s.size() ? s[k] + (h - static_cast<double>(k)) * (s[k + 1] - s[k]) : s.back();
}

/// @brief One column of the rows.
/// @param data Rows.
/// @param f Column.
/// @return The values.
std::vector<double> column(const Rows& data, std::size_t f) {
  std::vector<double> c;
  for (const auto& r : data) c.push_back(r[f]);
  return c;
}

/// @brief Solves a small dense system by Gaussian elimination with partial pivoting.
/// @param a Matrix (modified).
/// @param b Right-hand side (modified).
/// @return The solution.
std::vector<double> solve(std::vector<std::vector<double>> a, std::vector<double> b) {
  const std::size_t n = b.size();
  for (std::size_t c = 0; c < n; ++c) {
    std::size_t piv = c;
    for (std::size_t r = c + 1; r < n; ++r)
      if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
    std::swap(a[c], a[piv]), std::swap(b[c], b[piv]);
    for (std::size_t r = c + 1; r < n; ++r) {
      const double f = a[r][c] / a[c][c];
      for (std::size_t k = c; k < n; ++k) a[r][k] -= f * a[c][k];
      b[r] -= f * b[c];
    }
  }
  std::vector<double> x(n);
  for (std::size_t r = n; r-- > 0;) {
    double v = b[r];
    for (std::size_t k = r + 1; k < n; ++k) v -= a[r][k] * x[k];
    x[r] = v / a[r][r];
  }
  return x;
}

/// @brief Blue-to-red colour for a position in [0, 1].
/// @param t Position.
/// @return The colour.
RGBA low_high(double t) {
  t = std::clamp(t, 0.0, 1.0);
  const RGBA a{37, 99, 235}, m{124, 58, 237}, b{220, 38, 38};
  auto mix = [](RGBA p, RGBA q, double u) {
    return RGBA{static_cast<std::uint8_t>(std::lround(p.r + (q.r - p.r) * u)),
                static_cast<std::uint8_t>(std::lround(p.g + (q.g - p.g) * u)),
                static_cast<std::uint8_t>(std::lround(p.b + (q.b - p.b) * u))};
  };
  return t < 0.5 ? mix(a, m, 2 * t) : mix(m, b, 2 * t - 1);
}

/// @brief Positions of each value within its column's range, in [0, 1] (0.5 when constant).
/// @param v Values.
/// @return The positions.
std::vector<double> unit_positions(const std::vector<double>& v) {
  const auto [lo, hi] = std::ranges::minmax(v);
  std::vector<double> out;
  for (double x : v) out.push_back(hi > lo ? (x - lo) / (hi - lo) : 0.5);
  return out;
}

/// @brief Edges at quantiles 0, 1/K, …, 1 of a column, with duplicates removed.
/// @param values Column.
/// @param intervals K.
/// @return Increasing edges (at least two unless the column is constant).
std::vector<double> quantile_edges(std::vector<double> values, std::size_t intervals) {
  std::ranges::sort(values);
  std::vector<double> e;
  for (std::size_t k = 0; k <= intervals; ++k) {
    const double q = quantile_sorted(values, static_cast<double>(k) / static_cast<double>(intervals));
    if (e.empty() || q > e.back()) e.push_back(q);
  }
  return e;
}

/// @brief Interval index of @p x among @p edges (first interval closed on the left).
/// @param edges Increasing edges.
/// @param x Value.
/// @return Index in [0, edges.size() − 2].
std::size_t interval_of(const std::vector<double>& edges, double x) {
  const auto it = std::lower_bound(edges.begin() + 1, edges.end(), x);
  const auto k  = static_cast<std::size_t>(it - edges.begin());
  return std::clamp<std::size_t>(k, 1, edges.size() - 1) - 1;
}

/// @brief Draws horizontal bars from 0 to each value, ordered by @p order with order[0] at the top.
/// @param plot Plot.
/// @param values Bar lengths.
/// @param order Display order.
/// @param color Bar colour (or sign colours when @p signed_colors).
/// @param signed_colors Colour by sign.
/// @return y position of each feature (by feature index).
std::vector<double> hbars(RPlot& plot, const std::vector<double>& values, const std::vector<std::size_t>& order, RGBA color,
                          bool signed_colors = false) {
  std::vector<double> y(values.size(), std::numeric_limits<double>::quiet_NaN());
  for (std::size_t r = 0; r < order.size(); ++r) {
    const auto   f = order[r];
    const double c = static_cast<double>(order.size() - 1 - r);
    y[f]           = c;
    const RGBA col = signed_colors ? (values[f] >= 0 ? kPositive : kNegative) : color;
    plot.polygon({0, values[f], values[f], 0}, {c - 0.35, c - 0.35, c + 0.35, c + 0.35}, col, true);
  }
  return y;
}

/// @brief Y ticks naming the features at their bar positions.
/// @param plot Plot.
/// @param order Display order.
/// @param labels Label per feature index.
void bar_ticks(RPlot& plot, const std::vector<std::size_t>& order, const std::vector<std::string>& labels) {
  std::vector<double>      t;
  std::vector<std::string> l;
  for (std::size_t r = 0; r < order.size(); ++r) t.push_back(static_cast<double>(order.size() - 1 - r)), l.push_back(labels[order[r]]);
  plot.y_ticks(t, l).y_limits(-0.7, static_cast<double>(order.size()) - 0.3);
}

/// @brief Pearson correlation (0 when either side is constant).
/// @param a First.
/// @param b Second.
/// @return r.
double pearson(const std::vector<double>& a, const std::vector<double>& b) {
  const double ma = mean_of(a), mb = mean_of(b);
  double sab = 0, saa = 0, sbb = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    sab += (a[i] - ma) * (b[i] - mb), saa += (a[i] - ma) * (a[i] - ma), sbb += (b[i] - mb) * (b[i] - mb);
  return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
}

} // namespace

RPlot plot_feature_importance(const std::vector<double>& importance, const std::vector<std::string>& names,
                              const std::vector<double>& lower, const std::vector<double>& upper, std::size_t top) {
  if (names.size() != importance.size() || importance.empty())
    throw std::invalid_argument("plot_feature_importance: one name per importance");
  if (lower.size() != upper.size() || (!lower.empty() && lower.size() != importance.size()))
    throw std::invalid_argument("plot_feature_importance: one interval bound per feature");
  std::vector<std::size_t> order(importance.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return importance[a] > importance[b]; });
  if (top && top < order.size()) order.resize(top);
  auto plot = RPlot::create();
  const auto y = hbars(plot, importance, order, RGBA{37, 99, 235});
  if (!lower.empty()) {
    std::vector<double> x0, y0, x1, y1;
    for (auto f : order) x0.push_back(lower[f]), y0.push_back(y[f]), x1.push_back(upper[f]), y1.push_back(y[f]);
    plot.segments(x0, y0, x1, y1, kInk, 1.5);
  }
  bar_ticks(plot, order, names);
  plot.abline_v(0.0, kInk, 1.0);
  plot.title("Feature importance").x_label("Importance").y_label("");
  return plot;
}

PermutationImportance permutation_importance(
    const Rows& data, const std::vector<double>& truth, const RowPredictor& predict,
    const std::function<double(const std::vector<double>&, const std::vector<double>&)>& score, std::size_t repeats,
    bool lower_is_better, std::uint64_t seed) {
  const std::size_t p = columns(data, "permutation_importance");
  if (truth.size() != data.size()) throw std::invalid_argument("permutation_importance: one response per row");
  PermutationImportance r;
  r.baseline = score(truth, run(predict, data));
  std::mt19937_64 gen(seed);
  repeats = std::max<std::size_t>(repeats, 1);
  for (std::size_t f = 0; f < p; ++f) {
    std::vector<double> drops;
    auto                shuffled = data;
    auto                col      = column(data, f);
    for (std::size_t k = 0; k < repeats; ++k) {
      std::shuffle(col.begin(), col.end(), gen);
      for (std::size_t i = 0; i < data.size(); ++i) shuffled[i][f] = col[i];
      const double s = score(truth, run(predict, shuffled));
      drops.push_back(lower_is_better ? s - r.baseline : r.baseline - s);
    }
    const double m = mean_of(drops);
    double       ss = 0;
    for (double d : drops) ss += (d - m) * (d - m);
    r.drops.push_back(drops), r.mean.push_back(m);
    r.sd.push_back(drops.size() > 1 ? std::sqrt(ss / static_cast<double>(drops.size() - 1)) : 0.0);
  }
  return r;
}

RPlot plot_permutation_importance(const PermutationImportance& importance, const std::vector<std::string>& names) {
  if (names.size() != importance.mean.size()) throw std::invalid_argument("plot_permutation_importance: one name per feature");
  std::vector<std::size_t> order(names.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return importance.mean[a] > importance.mean[b]; });
  auto plot = RPlot::create();
  const auto y = hbars(plot, importance.mean, order, RGBA{147, 197, 253});
  std::vector<double> x0, y0, x1, y1, px, py;
  for (auto f : order) {
    x0.push_back(importance.mean[f] - importance.sd[f]), y0.push_back(y[f]);
    x1.push_back(importance.mean[f] + importance.sd[f]), y1.push_back(y[f]);
    for (std::size_t k = 0; k < importance.drops[f].size(); ++k)
      px.push_back(importance.drops[f][k]),
          py.push_back(y[f] + 0.25 * (static_cast<double>(k % 5) / 4.0 - 0.5));
  }
  plot.segments(x0, y0, x1, y1, kInk, 1.6);
  plot.points(px, py, RGBA{30, 64, 175, 0.7}, 2.5);
  bar_ticks(plot, order, names);
  plot.abline_v(0.0, kInk, 1.0);
  plot.title("Permutation importance").subtitle("baseline score " + graphics::format_value(importance.baseline, 4))
      .x_label("Score lost when the feature is shuffled").y_label("");
  return plot;
}

std::vector<double> feature_grid(const Rows& data, std::size_t feature, std::size_t points, double trim) {
  const std::size_t p = columns(data, "feature_grid");
  if (feature >= p) throw std::invalid_argument("feature_grid: feature out of range");
  auto v = column(data, feature);
  std::ranges::sort(v);
  const double lo = quantile_sorted(v, trim), hi = quantile_sorted(v, 1 - trim);
  points = std::max<std::size_t>(points, 2);
  std::vector<double> g;
  for (std::size_t k = 0; k < points; ++k) g.push_back(lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(points - 1));
  return g;
}

PartialDependence partial_dependence(const Rows& data, const RowPredictor& predict, std::size_t feature,
                                     std::vector<double> grid) {
  const std::size_t p = columns(data, "partial_dependence");
  if (feature >= p) throw std::invalid_argument("partial_dependence: feature out of range");
  if (grid.empty()) grid = feature_grid(data, feature);
  PartialDependence pd;
  pd.feature = feature, pd.grid = grid, pd.observed = column(data, feature);
  pd.ice.assign(data.size(), std::vector<double>(grid.size()));
  // One batch: every row at every grid value.
  Rows batch;
  batch.reserve(data.size() * grid.size());
  for (const auto& r : data)
    for (double g : grid) {
      batch.push_back(r);
      batch.back()[feature] = g;
    }
  const auto out = run(predict, batch);
  for (std::size_t i = 0; i < data.size(); ++i)
    for (std::size_t g = 0; g < grid.size(); ++g) pd.ice[i][g] = out[i * grid.size() + g];
  for (std::size_t g = 0; g < grid.size(); ++g) {
    double s = 0;
    for (const auto& c : pd.ice) s += c[g];
    pd.average.push_back(s / static_cast<double>(data.size()));
  }
  return pd;
}

RPlot plot_partial_dependence(const PartialDependence& pd, const std::string& name, const PartialDependenceOptions& options) {
  auto plot = RPlot::create();
  const auto shift = [&](const std::vector<double>& c) {
    if (!options.centered) return c;
    std::vector<double> o;
    for (double v : c) o.push_back(v - c.front());
    return o;
  };
  double ymin = std::numeric_limits<double>::infinity();
  if (options.ice && !pd.ice.empty()) {
    const std::size_t n = pd.ice.size(), m = std::min(n, std::max<std::size_t>(options.max_curves, 1));
    for (std::size_t k = 0; k < m; ++k) {
      const auto c = shift(pd.ice[k * n / m]);
      ymin = std::min(ymin, *std::ranges::min_element(c));
      plot.lines(pd.grid, c, RGBA{148, 163, 184, 0.45}, 0.8);
    }
  }
  const auto avg = shift(pd.average);
  ymin = std::min(ymin, *std::ranges::min_element(avg));
  plot.lines(pd.grid, avg, kPositive, 2.6);
  if (options.rug && !pd.observed.empty()) {
    double ymax = *std::ranges::max_element(avg);
    if (options.ice)
      for (const auto& c : pd.ice) { const auto sc = shift(c); ymax = std::max(ymax, *std::ranges::max_element(sc)); }
    const double h = 0.03 * std::max(ymax - ymin, 1e-9);
    std::vector<double> x0, y0, x1, y1;
    for (double v : pd.observed)
      if (v >= pd.grid.front() && v <= pd.grid.back()) x0.push_back(v), y0.push_back(ymin - 2 * h), x1.push_back(v), y1.push_back(ymin - h);
    plot.segments(x0, y0, x1, y1, RGBA{17, 24, 39, 0.5}, 1.0);
  }
  plot.title(options.ice ? (options.centered ? "Centred ICE and partial dependence" : "ICE and partial dependence") : "Partial dependence")
      .x_label(name).y_label(options.centered ? "Change in prediction" : "Prediction");
  return plot;
}

PartialDependence2D partial_dependence_2d(const Rows& data, const RowPredictor& predict, std::size_t f1, std::size_t f2,
                                          std::size_t points) {
  const std::size_t p = columns(data, "partial_dependence_2d");
  if (f1 >= p || f2 >= p || f1 == f2) throw std::invalid_argument("partial_dependence_2d: features must differ and be in range");
  PartialDependence2D pd{feature_grid(data, f1, points), feature_grid(data, f2, points), {}};
  pd.z.assign(pd.x.size(), std::vector<double>(pd.y.size()));
  for (std::size_t i = 0; i < pd.x.size(); ++i) {
    Rows batch;
    for (std::size_t j = 0; j < pd.y.size(); ++j)
      for (const auto& r : data) {
        batch.push_back(r);
        batch.back()[f1] = pd.x[i], batch.back()[f2] = pd.y[j];
      }
    const auto out = run(predict, batch);
    for (std::size_t j = 0; j < pd.y.size(); ++j)
      pd.z[i][j] = std::accumulate(out.begin() + static_cast<std::ptrdiff_t>(j * data.size()),
                                   out.begin() + static_cast<std::ptrdiff_t>((j + 1) * data.size()), 0.0) /
                   static_cast<double>(data.size());
  }
  return pd;
}

RPlot plot_partial_dependence_2d(const PartialDependence2D& pd, const Rows& data, std::size_t f1, std::size_t f2,
                                 const std::string& x_name, const std::string& y_name) {
  std::vector<double> all;
  for (const auto& r : pd.z) all.insert(all.end(), r.begin(), r.end());
  const auto scale = graphics::ColorScale::fit(all, graphics::viridis_colors(256));
  std::vector<double> levels;
  for (int k = 0; k <= 12; ++k) levels.push_back(scale.low + (scale.high - scale.low) * k / 12.0);
  if (!(scale.high > scale.low)) levels = {scale.low - 0.5, scale.low + 0.5};
  auto plot = RPlot::create();
  graphics::add_filled_contours(plot, pd.x, pd.y, pd.z,
                                {.levels = levels, .scale = scale, .draw_lines = true, .line_color = RGBA{255, 255, 255, 0.4},
                                 .color_bar = true, .color_bar_label = "mean prediction"});
  if (!data.empty()) plot.points(column(data, f1), column(data, f2), RGBA{255, 255, 255, 0.85}, 2.5);
  plot.title("Two-way partial dependence").x_label(x_name).y_label(y_name);
  return plot;
}

AccumulatedEffects accumulated_local_effects(const Rows& data, const RowPredictor& predict, std::size_t feature,
                                             std::size_t intervals) {
  const std::size_t p = columns(data, "accumulated_local_effects");
  if (feature >= p) throw std::invalid_argument("accumulated_local_effects: feature out of range");
  AccumulatedEffects a;
  a.observed = column(data, feature);
  a.edges    = quantile_edges(a.observed, std::max<std::size_t>(intervals, 1));
  if (a.edges.size() < 2) {
    a.effect = {0.0};
    return a;
  }
  const std::size_t K = a.edges.size() - 1;
  Rows lo, hi;
  std::vector<std::size_t> cell;
  for (const auto& r : data) {
    const auto k = interval_of(a.edges, r[feature]);
    cell.push_back(k);
    lo.push_back(r), hi.push_back(r);
    lo.back()[feature] = a.edges[k], hi.back()[feature] = a.edges[k + 1];
  }
  const auto flo = run(predict, lo), fhi = run(predict, hi);
  std::vector<double> sum(K, 0.0);
  a.count.assign(K, 0);
  for (std::size_t i = 0; i < data.size(); ++i) sum[cell[i]] += fhi[i] - flo[i], ++a.count[cell[i]];
  a.effect = {0.0};
  for (std::size_t k = 0; k < K; ++k) a.effect.push_back(a.effect.back() + (a.count[k] ? sum[k] / static_cast<double>(a.count[k]) : 0.0));
  double centre = 0;
  for (std::size_t k = 0; k < K; ++k) centre += static_cast<double>(a.count[k]) * (a.effect[k] + a.effect[k + 1]) / 2;
  centre /= static_cast<double>(data.size());
  for (auto& e : a.effect) e -= centre;
  return a;
}

AccumulatedEffects2D accumulated_local_effects_2d(const Rows& data, const RowPredictor& predict, std::size_t f1,
                                                  std::size_t f2, std::size_t intervals) {
  const std::size_t p = columns(data, "accumulated_local_effects_2d");
  if (f1 >= p || f2 >= p || f1 == f2) throw std::invalid_argument("accumulated_local_effects_2d: features must differ and be in range");
  AccumulatedEffects2D a;
  a.x_edges = quantile_edges(column(data, f1), std::max<std::size_t>(intervals, 1));
  a.y_edges = quantile_edges(column(data, f2), std::max<std::size_t>(intervals, 1));
  const std::size_t K = a.x_edges.size(), L = a.y_edges.size();
  a.z.assign(K, std::vector<double>(L, 0.0));
  if (K < 2 || L < 2) return a;
  Rows corners;
  std::vector<std::pair<std::size_t, std::size_t>> cell;
  for (const auto& r : data) {
    const auto i = interval_of(a.x_edges, r[f1]), j = interval_of(a.y_edges, r[f2]);
    cell.push_back({i, j});
    for (int c = 0; c < 4; ++c) {
      corners.push_back(r);
      corners.back()[f1] = a.x_edges[i + (c & 1)], corners.back()[f2] = a.y_edges[j + (c >> 1)];
    }
  }
  const auto f = run(predict, corners);
  std::vector<std::vector<double>> delta(K - 1, std::vector<double>(L - 1, 0.0)), count(K - 1, std::vector<double>(L - 1, 0.0));
  for (std::size_t r = 0; r < data.size(); ++r) {
    const auto [i, j] = cell[r];
    const double* c   = &f[4 * r];
    delta[i][j] += c[3] - c[2] - c[1] + c[0];
    count[i][j] += 1;
  }
  for (std::size_t i = 0; i + 1 < K; ++i)
    for (std::size_t j = 0; j + 1 < L; ++j)
      if (count[i][j] > 0) delta[i][j] /= count[i][j];
  for (std::size_t i = 1; i < K; ++i)
    for (std::size_t j = 1; j < L; ++j)
      a.z[i][j] = delta[i - 1][j - 1] + a.z[i - 1][j] + a.z[i][j - 1] - a.z[i - 1][j - 1];
  // Double-centre with cell counts mapped to edge weights.
  std::vector<double> wx(K, 0.0), wy(L, 0.0);
  double total = 0;
  for (std::size_t i = 0; i + 1 < K; ++i)
    for (std::size_t j = 0; j + 1 < L; ++j) {
      const double c = count[i][j] / 4;
      wx[i] += 2 * c, wx[i + 1] += 2 * c, wy[j] += 2 * c, wy[j + 1] += 2 * c, total += 4 * c;
    }
  std::vector<double> row(K, 0.0), col(L, 0.0);
  double grand = 0;
  for (std::size_t i = 0; i < K; ++i)
    for (std::size_t j = 0; j < L; ++j) {
      row[i] += wy[j] * a.z[i][j] / total, col[j] += wx[i] * a.z[i][j] / total;
      grand += wx[i] * wy[j] * a.z[i][j] / (total * total);
    }
  for (std::size_t i = 0; i < K; ++i)
    for (std::size_t j = 0; j < L; ++j) a.z[i][j] += grand - row[i] - col[j];
  return a;
}

RPlot plot_ale(const AccumulatedEffects& ale, const std::string& name) {
  auto plot = RPlot::create();
  plot.abline_h(0.0, RGBA{156, 163, 175}, 1.0);
  plot.lines(ale.edges, ale.effect, kPositive, 2.4).points(ale.edges, ale.effect, kPositive, 3.0);
  const auto [lo, hi] = std::ranges::minmax(ale.effect);
  const double h = 0.03 * std::max(hi - lo, 1e-9);
  std::vector<double> x0, y0, x1, y1;
  for (double v : ale.observed) x0.push_back(v), y0.push_back(lo - 2 * h), x1.push_back(v), y1.push_back(lo - h);
  plot.segments(x0, y0, x1, y1, RGBA{17, 24, 39, 0.5}, 1.0);
  plot.title("Accumulated local effect").x_label(name).y_label("Accumulated local effect");
  return plot;
}

RPlot plot_ale_2d(const AccumulatedEffects2D& ale, const std::string& x_name, const std::string& y_name) {
  double m = 0;
  for (const auto& r : ale.z)
    for (double v : r) m = std::max(m, std::abs(v));
  if (m == 0) m = 1;
  std::vector<double> levels;
  for (int k = 0; k <= 10; ++k) levels.push_back(-m + 2 * m * k / 10.0);
  auto plot = RPlot::create();
  graphics::add_filled_contours(plot, ale.x_edges, ale.y_edges, ale.z,
                                {.levels = levels, .scale = graphics::ColorScale::diverging(-m, m, 0.0), .draw_lines = false,
                                 .color_bar = true, .color_bar_label = "interaction"});
  plot.title("Second-order accumulated local effect").x_label(x_name).y_label(y_name);
  return plot;
}

ShapleyValues shapley_values(const Rows& explain, const Rows& background, const RowPredictor& predict, std::size_t samples,
                             std::uint64_t seed) {
  const std::size_t p = columns(explain, "shapley_values");
  if (columns(background, "shapley_values") != p) throw std::invalid_argument("shapley_values: background has a different width");
  ShapleyValues s;
  s.rows     = explain;
  s.baseline = mean_of(run(predict, background));
  const std::size_t nb = background.size();
  // v(S) for one row: mean over background with S taken from x.
  auto value_batch = [&](const std::vector<double>& x, const std::vector<std::vector<bool>>& coalitions) {
    Rows batch;
    batch.reserve(coalitions.size() * nb);
    for (const auto& S : coalitions)
      for (const auto& b : background) {
        batch.push_back(b);
        for (std::size_t f = 0; f < p; ++f)
          if (S[f]) batch.back()[f] = x[f];
      }
    const auto out = run(predict, batch);
    std::vector<double> v(coalitions.size());
    for (std::size_t c = 0; c < coalitions.size(); ++c)
      v[c] = std::accumulate(out.begin() + static_cast<std::ptrdiff_t>(c * nb), out.begin() + static_cast<std::ptrdiff_t>((c + 1) * nb), 0.0) /
             static_cast<double>(nb);
    return v;
  };
  s.exact = samples == 0 && p <= 12;
  std::mt19937_64 gen(seed);
  for (const auto& x : explain) {
    std::vector<double> phi(p, 0.0);
    if (s.exact) {
      const std::size_t m = std::size_t{1} << p;
      std::vector<std::vector<bool>> all(m, std::vector<bool>(p));
      for (std::size_t mask = 0; mask < m; ++mask)
        for (std::size_t f = 0; f < p; ++f) all[mask][f] = (mask >> f) & 1u;
      const auto v = value_batch(x, all);
      std::vector<double> weight(p, 0.0);  // weight by coalition size |S| (without f): |S|!(p−|S|−1)!/p!
      for (std::size_t k = 0; k < p; ++k)
        weight[k] = std::exp(std::lgamma(k + 1.0) + std::lgamma(static_cast<double>(p - k)) - std::lgamma(p + 1.0));
      for (std::size_t mask = 0; mask < m; ++mask)
        for (std::size_t f = 0; f < p; ++f)
          if (!((mask >> f) & 1u)) phi[f] += weight[static_cast<std::size_t>(std::popcount(mask))] * (v[mask | (std::size_t{1} << f)] - v[mask]);
    } else {
      const std::size_t orders = std::max<std::size_t>(samples, 2);
      std::vector<std::size_t> perm(p);
      std::iota(perm.begin(), perm.end(), 0);
      for (std::size_t o = 0; o < orders; ++o) {
        if (o % 2 == 0) std::shuffle(perm.begin(), perm.end(), gen);
        else std::ranges::reverse(perm);  // antithetic pair
        std::vector<std::vector<bool>> chain(p + 1, std::vector<bool>(p, false));
        for (std::size_t k = 1; k <= p; ++k) {
          chain[k] = chain[k - 1];
          chain[k][perm[k - 1]] = true;
        }
        const auto v = value_batch(x, chain);
        for (std::size_t k = 1; k <= p; ++k) phi[perm[k - 1]] += (v[k] - v[k - 1]) / static_cast<double>(orders);
      }
    }
    s.values.push_back(phi);
  }
  return s;
}

RPlot plot_shap_summary(const ShapleyValues& shap, const std::vector<std::string>& names) {
  if (shap.values.empty() || names.size() != shap.values[0].size()) throw std::invalid_argument("plot_shap_summary: one name per feature");
  const std::size_t p = names.size(), n = shap.values.size();
  std::vector<double> mean_abs(p, 0.0);
  for (const auto& v : shap.values)
    for (std::size_t f = 0; f < p; ++f) mean_abs[f] += std::abs(v[f]) / static_cast<double>(n);
  std::vector<std::size_t> order(p);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return mean_abs[a] > mean_abs[b]; });
  double lo = 0, hi = 0;
  for (const auto& v : shap.values)
    for (double x : v) lo = std::min(lo, x), hi = std::max(hi, x);
  const double width = std::max(hi - lo, 1e-12) / 60;
  auto plot = RPlot::create();
  plot.abline_v(0.0, RGBA{156, 163, 175}, 1.0);
  for (std::size_t r = 0; r < p; ++r) {
    const auto f = order[r];
    const double base = static_cast<double>(p - 1 - r);
    std::vector<double> phi, vals;
    for (std::size_t i = 0; i < n; ++i) phi.push_back(shap.values[i][f]), vals.push_back(shap.rows[i][f]);
    const auto pos = unit_positions(vals);
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::ranges::sort(idx, [&](std::size_t a, std::size_t b) { return phi[a] < phi[b]; });
    std::map<long, int> used;
    std::vector<double> xs, ys;
    std::vector<RGBA>   cs;
    for (auto i : idx) {
      const long bin = std::lround((phi[i] - lo) / width);
      const int  k   = used[bin]++;
      const double off = std::min(0.4, 0.045 * static_cast<double>((k + 1) / 2)) * (k % 2 ? 1 : -1);
      xs.push_back(phi[i]), ys.push_back(base + off), cs.push_back(low_high(pos[i]));
    }
    plot.points_colored(xs, ys, cs, 3.0);
  }
  std::vector<std::string> labels;
  for (std::size_t f = 0; f < p; ++f) labels.push_back(std::format("{} ({})", names[f], graphics::format_value(mean_abs[f], 3)));
  bar_ticks(plot, order, labels);
  plot.legend({"low feature value", "high feature value"}, {low_high(0), low_high(1)});
  plot.title("Shapley summary").subtitle("features ordered by mean |Shapley value| (in brackets)")
      .x_label("Shapley value").y_label("");
  return plot;
}

RPlot plot_shap_waterfall(const ShapleyValues& shap, std::size_t row, const std::vector<std::string>& names,
                          std::size_t max_features) {
  if (row >= shap.values.size()) throw std::out_of_range("plot_shap_waterfall: row out of range");
  const auto& phi = shap.values[row];
  if (names.size() != phi.size()) throw std::invalid_argument("plot_shap_waterfall: one name per feature");
  std::vector<std::size_t> order(phi.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return std::abs(phi[a]) > std::abs(phi[b]); });
  std::vector<std::pair<std::string, double>> steps;  // top first
  max_features = std::max<std::size_t>(max_features, 1);
  double rest = 0;
  std::size_t pooled = 0;
  for (std::size_t r = 0; r < order.size(); ++r) {
    const auto f = order[r];
    if (r < max_features) steps.push_back({std::format("{} = {}", names[f], graphics::format_value(shap.rows[row][f], 4)), phi[f]});
    else rest += phi[f], ++pooled;
  }
  if (pooled) steps.push_back({std::format("{} other features", pooled), rest});
  auto plot = RPlot::create();
  double at = shap.baseline;
  const double total = std::accumulate(phi.begin(), phi.end(), 0.0);
  // Draw from the bottom (last step) up to the top (largest).
  std::vector<double>      ticks;
  std::vector<std::string> labels;
  const std::size_t        m = steps.size();
  for (std::size_t k = m; k-- > 0;) {
    const double y = static_cast<double>(m - 1 - k), v = steps[k].second;
    const RGBA   c = v >= 0 ? kPositive : kNegative;
    plot.polygon({at, at + v, at + v, at}, {y - 0.35, y - 0.35, y + 0.35, y + 0.35}, c, true);
    plot.text(at + v + (v >= 0 ? 1 : -1) * 0.04 * std::max(std::abs(total), 1e-9), y,
              (v >= 0 ? "+" : "") + graphics::format_value(v, 3), c, 10);
    if (k + 1 < m) plot.segments({at}, {y - 0.65}, {at}, {y - 0.35}, RGBA{156, 163, 175}, 1.0);
    at += v;
    ticks.push_back(y), labels.push_back(steps[k].first);
  }
  plot.abline_v(shap.baseline, RGBA{156, 163, 175}, 1.0).abline_v(at, kInk, 1.2);
  plot.y_ticks(ticks, labels).y_limits(-0.7, static_cast<double>(m) - 0.3);
  plot.title("Prediction breakdown (Shapley waterfall)")
      .subtitle(std::format("baseline {} → prediction {}", graphics::format_value(shap.baseline, 4), graphics::format_value(at, 4)))
      .x_label("Prediction").y_label("");
  return plot;
}

RPlot plot_shap_force(const ShapleyValues& shap, std::size_t row, const std::vector<std::string>& names) {
  if (row >= shap.values.size()) throw std::out_of_range("plot_shap_force: row out of range");
  const auto& phi = shap.values[row];
  if (names.size() != phi.size()) throw std::invalid_argument("plot_shap_force: one name per feature");
  const double pred = shap.baseline + std::accumulate(phi.begin(), phi.end(), 0.0);
  std::vector<std::size_t> pos, neg;
  for (std::size_t f = 0; f < phi.size(); ++f) (phi[f] >= 0 ? pos : neg).push_back(f);
  std::ranges::sort(pos, [&](std::size_t a, std::size_t b) { return phi[a] > phi[b]; });
  std::ranges::sort(neg, [&](std::size_t a, std::size_t b) { return phi[a] < phi[b]; });
  auto plot = RPlot::create();
  double span = 0;
  for (double v : phi) span += std::abs(v);
  span = std::max(span, 1e-9);
  auto block = [&](double from, double to, RGBA c, const std::string& label, int k) {
    plot.polygon({from, to, to, from}, {-0.2, -0.2, 0.2, 0.2}, c, true);
    plot.segments({to}, {-0.2}, {to}, {0.2}, RGBA{255, 255, 255}, 1.5);
    if (std::abs(to - from) > 0.04 * span) plot.text((from + to) / 2, k % 2 ? -0.42 : -0.32, label, c, 10);
  };
  double at = pred;  // positives occupy [pred − Σpos, pred], largest next to the prediction
  int k = 0;
  for (auto f : pos) {
    block(at - phi[f], at, RGBA{248, 113, 113}, names[f], k++);
    at -= phi[f];
  }
  at = pred;
  for (auto f : neg) {
    block(at, at - phi[f], RGBA{96, 165, 250}, names[f], k++);
    at -= phi[f];
  }
  plot.abline_v(shap.baseline, RGBA{156, 163, 175}, 1.2).abline_v(pred, kInk, 1.6);
  plot.text(pred, 0.38, "f(x) = " + graphics::format_value(pred, 4), kInk, 12);
  plot.text(shap.baseline, 0.3, "baseline", RGBA{107, 114, 128}, 10);
  plot.y_limits(-0.6, 0.55).y_ticks({}, {}).show_grid(false);
  plot.title("Shapley force plot")
      .subtitle(std::format("baseline {} → prediction {}", graphics::format_value(shap.baseline, 4), graphics::format_value(pred, 4)))
      .x_label("Prediction").y_label("");
  return plot;
}

RPlot plot_shap_dependence(const ShapleyValues& shap, std::size_t feature, const std::vector<std::string>& names,
                           std::size_t color_feature) {
  if (shap.values.empty() || names.size() != shap.values[0].size() || feature >= names.size())
    throw std::invalid_argument("plot_shap_dependence: bad feature or names");
  const std::size_t p = names.size(), n = shap.values.size();
  std::vector<double> x, phi;
  for (std::size_t i = 0; i < n; ++i) x.push_back(shap.rows[i][feature]), phi.push_back(shap.values[i][feature]);
  if (color_feature >= p) {
    // Residual of the attribution from its linear trend in the feature.
    const double mx = mean_of(x), my = mean_of(phi);
    double sxy = 0, sxx = 0;
    for (std::size_t i = 0; i < n; ++i) sxy += (x[i] - mx) * (phi[i] - my), sxx += (x[i] - mx) * (x[i] - mx);
    const double b = sxx > 0 ? sxy / sxx : 0.0;
    std::vector<double> res;
    for (std::size_t i = 0; i < n; ++i) res.push_back(phi[i] - my - b * (x[i] - mx));
    double best = -1;
    for (std::size_t f = 0; f < p; ++f) {
      if (f == feature) continue;
      std::vector<double> c;
      for (const auto& r : shap.rows) c.push_back(r[f]);
      const double r = std::abs(pearson(res, c));
      if (r > best) best = r, color_feature = f;
    }
  }
  auto plot = RPlot::create();
  plot.abline_h(0.0, RGBA{156, 163, 175}, 1.0);
  if (color_feature < p) {
    std::vector<double> c;
    for (const auto& r : shap.rows) c.push_back(r[color_feature]);
    std::vector<RGBA> cols;
    for (double t : unit_positions(c)) cols.push_back(low_high(t));
    plot.points_colored(x, phi, cols, 3.5);
    plot.legend({"low " + names[color_feature], "high " + names[color_feature]}, {low_high(0), low_high(1)});
    plot.subtitle("coloured by " + names[color_feature]);
  } else {
    plot.points(x, phi, kNegative, 3.5);
  }
  plot.title("Shapley dependence: " + names[feature]).x_label(names[feature]).y_label("Shapley value of " + names[feature]);
  return plot;
}

LocalSurrogate local_surrogate(const std::vector<double>& x, const Rows& data, const RowPredictor& predict,
                               std::size_t samples, double kernel_width, std::uint64_t seed) {
  const std::size_t p = columns(data, "local_surrogate");
  if (x.size() != p) throw std::invalid_argument("local_surrogate: observation width differs from data");
  std::vector<double> sd(p);
  for (std::size_t f = 0; f < p; ++f) {
    const auto c = column(data, f);
    const double m = mean_of(c);
    double ss = 0;
    for (double v : c) ss += (v - m) * (v - m);
    sd[f] = data.size() > 1 ? std::sqrt(ss / static_cast<double>(data.size() - 1)) : 1.0;
    if (!(sd[f] > 0)) sd[f] = 1.0;
  }
  if (kernel_width <= 0) kernel_width = 0.75 * std::sqrt(static_cast<double>(p));
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> z;
  samples = std::max<std::size_t>(samples, p + 2);
  Rows pts, zs;
  std::vector<double> w;
  pts.push_back(x), zs.push_back(std::vector<double>(p, 0.0)), w.push_back(1.0);
  for (std::size_t s = 1; s < samples; ++s) {
    std::vector<double> zz(p), pt(p);
    double d2 = 0;
    for (std::size_t f = 0; f < p; ++f) zz[f] = z(gen), pt[f] = x[f] + zz[f] * sd[f], d2 += zz[f] * zz[f];
    pts.push_back(pt), zs.push_back(zz), w.push_back(std::exp(-d2 / (kernel_width * kernel_width)));
  }
  const auto y = run(predict, pts);
  // Weighted least squares on [1, z] with a tiny ridge on the slopes.
  const std::size_t q = p + 1;
  std::vector<std::vector<double>> a(q, std::vector<double>(q, 0.0));
  std::vector<double> b(q, 0.0);
  for (std::size_t s = 0; s < pts.size(); ++s) {
    std::vector<double> row{1.0};
    row.insert(row.end(), zs[s].begin(), zs[s].end());
    for (std::size_t i = 0; i < q; ++i) {
      b[i] += w[s] * row[i] * y[s];
      for (std::size_t j = 0; j < q; ++j) a[i][j] += w[s] * row[i] * row[j];
    }
  }
  for (std::size_t i = 1; i < q; ++i) a[i][i] += 1e-8;
  const auto beta = solve(a, b);
  LocalSurrogate l;
  l.intercept = beta[0], l.coefficients.assign(beta.begin() + 1, beta.end()), l.prediction = y[0];
  double sw = 0, my = 0;
  for (std::size_t s = 0; s < y.size(); ++s) sw += w[s], my += w[s] * y[s];
  my /= sw;
  double sse = 0, sst = 0;
  for (std::size_t s = 0; s < y.size(); ++s) {
    double fit = beta[0];
    for (std::size_t f = 0; f < p; ++f) fit += beta[f + 1] * zs[s][f];
    sse += w[s] * (y[s] - fit) * (y[s] - fit), sst += w[s] * (y[s] - my) * (y[s] - my);
  }
  l.local_r2 = sst > 0 ? 1 - sse / sst : 1.0;
  return l;
}

RPlot plot_local_surrogate(const LocalSurrogate& surrogate, const std::vector<std::string>& names, const std::vector<double>& x) {
  const auto& c = surrogate.coefficients;
  if (names.size() != c.size() || (!x.empty() && x.size() != c.size()))
    throw std::invalid_argument("plot_local_surrogate: one name (and value) per coefficient");
  std::vector<std::size_t> order(c.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return std::abs(c[a]) > std::abs(c[b]); });
  auto plot = RPlot::create();
  hbars(plot, c, order, kPositive, true);
  std::vector<std::string> labels;
  for (std::size_t f = 0; f < c.size(); ++f)
    labels.push_back(x.empty() ? names[f] : std::format("{} = {}", names[f], graphics::format_value(x[f], 4)));
  bar_ticks(plot, order, labels);
  plot.abline_v(0.0, kInk, 1.0);
  plot.title("Local surrogate explanation")
      .subtitle(std::format("prediction {}, local R² {:.3f}", graphics::format_value(surrogate.prediction, 4), surrogate.local_r2))
      .x_label("Change in prediction per standard deviation").y_label("");
  return plot;
}

GlobalSurrogate global_surrogate(const Rows& data, const std::vector<std::string>& names, const RowPredictor& predict,
                                 std::size_t max_depth) {
  const std::size_t p = columns(data, "global_surrogate");
  if (names.size() != p) throw std::invalid_argument("global_surrogate: one name per column");
  const auto y = run(predict, data);
  std::string target = "model_prediction";
  while (std::ranges::find(names, target) != names.end()) target += "_";
  dstruct::DataFrame frame;
  std::string        formula = target + " ~ ";
  for (std::size_t f = 0; f < p; ++f) {
    frame.add_column(names[f], column(data, f));
    formula += (f ? " + " : "") + names[f];
  }
  frame.add_column(target, y);
  const DecisionTreeRegressor tree(frame, formula, {.max_depth = max_depth});
  const auto fit = tree.predict(frame);
  const double my = mean_of(y);
  double sse = 0, sst = 0;
  for (std::size_t i = 0; i < y.size(); ++i) sse += (y[i] - fit[i]) * (y[i] - fit[i]), sst += (y[i] - my) * (y[i] - my);
  return {tree.plot_tree(), sst > 0 ? 1 - sse / sst : 1.0, max_depth};
}

std::vector<std::vector<double>> friedman_h(const Rows& data, const RowPredictor& predict, std::size_t max_rows) {
  const std::size_t p = columns(data, "friedman_h");
  Rows rows;
  const std::size_t n = data.size(), m = std::min(n, std::max<std::size_t>(max_rows, 2));
  for (std::size_t k = 0; k < m; ++k) rows.push_back(data[k * n / m]);
  // pd(S)[i]: mean over rows r of f(r with S from rows[i]), centred over i.
  auto pd = [&](const std::vector<std::size_t>& S) {
    Rows batch;
    for (const auto& xi : rows)
      for (const auto& r : rows) {
        batch.push_back(r);
        for (auto f : S) batch.back()[f] = xi[f];
      }
    const auto out = run(predict, batch);
    std::vector<double> v(m);
    for (std::size_t i = 0; i < m; ++i)
      v[i] = std::accumulate(out.begin() + static_cast<std::ptrdiff_t>(i * m), out.begin() + static_cast<std::ptrdiff_t>((i + 1) * m), 0.0) /
             static_cast<double>(m);
    const double c = mean_of(v);
    for (auto& x : v) x -= c;
    return v;
  };
  std::vector<std::vector<double>> single;
  for (std::size_t f = 0; f < p; ++f) single.push_back(pd({f}));
  std::vector<std::vector<double>> h(p, std::vector<double>(p, 0.0));
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t k = j + 1; k < p; ++k) {
      const auto joint = pd({j, k});
      double num = 0, den = 0;
      for (std::size_t i = 0; i < m; ++i) {
        const double d = joint[i] - single[j][i] - single[k][i];
        num += d * d, den += joint[i] * joint[i];
      }
      h[j][k] = h[k][j] = den > 0 ? num / den : 0.0;
    }
  return h;
}

RPlot plot_interaction_strength(const std::vector<std::vector<double>>& h, const std::vector<std::string>& names) {
  const std::size_t p = names.size();
  if (h.size() != p) throw std::invalid_argument("plot_interaction_strength: one name per row");
  std::vector<std::vector<double>>      v(p, std::vector<double>(p, std::numeric_limits<double>::quiet_NaN()));
  std::vector<std::vector<std::string>> text(p, std::vector<std::string>(p));
  double hi = 0;
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = 0; j < i; ++j) v[i][j] = h[i][j], text[i][j] = graphics::format_value(h[i][j], 3), hi = std::max(hi, h[i][j]);
  auto scale = graphics::ColorScale::sequential(0.0, hi > 0 ? hi : 1.0, graphics::viridis_colors(256));
  scale.missing = RGBA{255, 255, 255, 0};
  auto plot = graphics::heatmap(v, {.row_labels = names, .col_labels = names, .scale = scale, .cell_text = text,
                                    .color_bar_label = "H²"});
  plot.title("Pairwise interaction strength (Friedman H²)");
  return plot;
}

graphics::RLayout plot_ceteris_paribus(const std::vector<double>& x, const Rows& data, const RowPredictor& predict,
                                       const std::vector<std::string>& names, std::size_t columns_) {
  const std::size_t p = columns(data, "plot_ceteris_paribus");
  if (x.size() != p || names.size() != p) throw std::invalid_argument("plot_ceteris_paribus: one value and name per feature");
  const double fx = run(predict, {x})[0];
  columns_ = std::clamp<std::size_t>(columns_, 1, p);
  const std::size_t rows = (p + columns_ - 1) / columns_;
  auto fig = graphics::RLayout::create(rows, columns_);
  fig.size(static_cast<int>(360 * columns_), static_cast<int>(300 * rows));
  for (std::size_t f = 0; f < p; ++f) {
    auto grid = feature_grid(data, f, 60);
    grid.push_back(x[f]);
    std::ranges::sort(grid);
    grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
    Rows batch;
    for (double g : grid) {
      batch.push_back(x);
      batch.back()[f] = g;
    }
    const auto y = run(predict, batch);
    auto plot = RPlot::create();
    plot.lines(grid, y, RGBA{37, 99, 235}, 2.0);
    plot.abline_h(fx, RGBA{156, 163, 175}, 1.0);
    plot.points({x[f]}, {fx}, kPositive, 6.0);
    plot.title(names[f]).x_label(names[f]).y_label("Prediction");
    fig.add(plot);
  }
  fig.title(std::format("Ceteris-paribus profile (prediction {})", graphics::format_value(fx, 4)));
  fig.fit_panels();
  return fig;
}

RPlot plot_group_breakdown(const std::vector<std::string>& group, const std::vector<double>& predicted,
                           const std::vector<double>& observed) {
  if (group.empty() || group.size() != predicted.size() || group.size() != observed.size())
    throw std::invalid_argument("plot_group_breakdown: three equal nonempty vectors required");
  std::map<std::string, std::vector<std::size_t>> rows;
  for (std::size_t i = 0; i < group.size(); ++i) rows[group[i]].push_back(i);
  std::vector<double> pos, mp, mo, lo, hi;
  std::vector<std::string> labels;
  double k = 0;
  for (const auto& [level, idx] : rows) {
    std::vector<double> p, o;
    for (auto i : idx) p.push_back(predicted[i]), o.push_back(observed[i]);
    const double m = mean_of(o);
    double ss = 0;
    for (double v : o) ss += (v - m) * (v - m);
    const double se = o.size() > 1 ? std::sqrt(ss / static_cast<double>(o.size() - 1) / static_cast<double>(o.size())) : 0.0;
    pos.push_back(k), mp.push_back(mean_of(p)), mo.push_back(m), lo.push_back(m - 1.96 * se), hi.push_back(m + 1.96 * se);
    labels.push_back(std::format("{} (n = {})", level, idx.size()));
    k += 1;
  }
  std::vector<double> pl, pr;
  for (double v : pos) pl.push_back(v - 0.12), pr.push_back(v + 0.12);
  auto plot = RPlot::create();
  plot.error_bars(pr, lo, hi, 0.08, kPositive, 1.4);
  plot.points(pr, mo, kPositive, 5.5).points(pl, mp, kNegative, 5.5);
  plot.legend({"mean prediction", "mean outcome ± 1.96 SE"}, {kNegative, kPositive});
  plot.x_ticks(pos, labels).x_limits(-0.6, k - 0.4);
  plot.title("Predictions and outcomes by group").x_label("").y_label("Mean");
  return plot;
}

} // namespace datamunge::stats
