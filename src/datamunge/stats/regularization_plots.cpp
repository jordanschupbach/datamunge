/// @file regularization_plots.cpp
/// @brief Figures for penalized regression, covariance estimation and partial least squares.

#include <datamunge/stats/regularization_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/linalg/eigen.hpp>
#include <datamunge/plot/graph_charts.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

std::string short_value(double v) { return graphics::format_value(v, std::abs(v) < 1 ? 3 : 2); }

std::vector<std::vector<double>> rows_of(const DenseMatrix<double>& m) {
  std::vector<std::vector<double>> r(m.rows(), std::vector<double>(m.cols()));
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) r[i][j] = m(i, j);
  return r;
}

void some_points(RPlot& p, const std::vector<double>& x, const std::vector<double>& y, RGBA c, double size,
                 const std::string& label) {
  if (!x.empty()) p.points(x, y, label, c, size);
}

RGBA faded(RGBA c, double alpha) {
  c.alpha = alpha;
  return c;
}

/// Diverging scale on [-1, 1] with positive values blue and negative red, matching network_plot().
graphics::ColorScale signed_scale() {
  auto colors = graphics::diverging_colors(255);
  std::ranges::reverse(colors);
  return graphics::ColorScale::diverging(-1, 1, 0, colors);
}

std::vector<std::string> numbered(std::size_t p) {
  std::vector<std::string> out;
  for (std::size_t j = 0; j < p; ++j) out.push_back(std::to_string(j + 1));
  return out;
}

void vertical(RPlot& p, double x, double lo, double hi, RGBA color, double width = 1.0) {
  p.lines({x, x}, {lo, hi}, color, width);
}

} // namespace

// ---------------------------------------------------------------- coefficient paths

CoefficientPath coefficient_path(std::vector<std::string> names, std::vector<double> lambda,
                                 const DenseMatrix<double>& coefficients, const DenseMatrix<double>& x,
                                 const std::vector<double>& y, const std::vector<double>& intercepts) {
  const std::size_t k = lambda.size(), p = names.size(), n = y.size();
  if (coefficients.rows() != k || coefficients.cols() != p || x.cols() != p || x.rows() != n ||
      (!intercepts.empty() && intercepts.size() != k) || k == 0 || n == 0)
    throw std::invalid_argument("coefficient_path: shapes of names, penalties, coefficients and data differ");
  const double ybar = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(n);
  double tss = 0;
  for (double v : y) tss += (v - ybar) * (v - ybar);
  std::vector<double> xbar(p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) xbar[j] += x(i, j) / static_cast<double>(n);
  CoefficientPath out{std::move(names), std::move(lambda), coefficients, {}, {}, {}, {}, {}};
  for (std::size_t r = 0; r < k; ++r) {
    double l1 = 0, b0 = ybar;
    std::size_t nz = 0;
    for (std::size_t j = 0; j < p; ++j) {
      l1 += std::abs(coefficients(r, j)), nz += coefficients(r, j) != 0.0;
      b0 -= xbar[j] * coefficients(r, j);
    }
    if (!intercepts.empty()) b0 = intercepts[r];
    double rss = 0;
    for (std::size_t i = 0; i < n; ++i) {
      double f = b0;
      for (std::size_t j = 0; j < p; ++j) f += x(i, j) * coefficients(r, j);
      rss += (y[i] - f) * (y[i] - f);
    }
    out.l1_norm.push_back(l1);
    out.nonzero.push_back(nz);
    out.deviance_explained.push_back(tss > 0 ? 1.0 - rss / tss : 0.0);
  }
  return out;
}

CoefficientPath coefficient_path(const ElasticNet& fit, const DenseMatrix<double>& x, const std::vector<double>& y) {
  if (fit.lambda_path().empty()) throw std::invalid_argument("coefficient_path: the elastic net has a fixed penalty");
  return coefficient_path(fit.predictor_names(), fit.lambda_path(), fit.path_coefficients(), x, y);
}

CoefficientPath coefficient_path(const std::vector<GroupLassoFit>& path, const DenseMatrix<double>& x,
                                 const std::vector<double>& y, const std::vector<std::size_t>& groups,
                                 std::vector<std::string> names, std::vector<std::string> group_names) {
  if (path.empty()) throw std::invalid_argument("coefficient_path: empty group lasso path");
  const std::size_t p = path.front().coefficients.size();
  if (groups.size() != p) throw std::invalid_argument("coefficient_path: one group label per coefficient");
  if (names.empty())
    for (std::size_t j = 0; j < p; ++j) names.push_back(std::format("x{}", j + 1));
  std::vector<std::size_t> labels(groups);
  std::ranges::sort(labels);
  labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
  if (group_names.empty())
    for (auto g : labels) group_names.push_back(std::to_string(g));
  if (group_names.size() != labels.size())
    throw std::invalid_argument("coefficient_path: one group name per distinct group label");
  DenseMatrix<double> b(path.size(), p);
  std::vector<double> lambda, b0;
  for (std::size_t r = 0; r < path.size(); ++r) {
    if (path[r].coefficients.size() != p) throw std::invalid_argument("coefficient_path: fits differ in size");
    for (std::size_t j = 0; j < p; ++j) b(r, j) = path[r].coefficients[j];
    lambda.push_back(path[r].lambda), b0.push_back(path[r].intercept);
  }
  auto out = coefficient_path(std::move(names), std::move(lambda), b, x, y, b0);
  for (auto g : groups)
    out.groups.push_back(static_cast<std::size_t>(std::ranges::lower_bound(labels, g) - labels.begin()));
  out.group_names = std::move(group_names);
  return out;
}

RPlot plot_coefficient_path(const CoefficientPath& path, PathAxis axis) {
  const std::size_t k = path.lambda.size(), p = path.names.size();
  if (k == 0 || p == 0) throw std::invalid_argument("plot_coefficient_path: empty path");
  std::vector<double> t(k);
  std::string label;
  for (std::size_t r = 0; r < k; ++r)
    t[r] = axis == PathAxis::log_lambda   ? std::log(std::max(path.lambda[r], 1e-300))
           : axis == PathAxis::l1_norm   ? path.l1_norm[r]
                                         : path.deviance_explained[r];
  label = axis == PathAxis::log_lambda  ? "log(penalty)"
          : axis == PathAxis::l1_norm  ? "L1 norm of the coefficients"
                                       : "Fraction of variance explained";
  double lo = 0, hi = 0;
  for (std::size_t r = 0; r < k; ++r)
    for (std::size_t j = 0; j < p; ++j) lo = std::min(lo, path.coefficients(r, j)), hi = std::max(hi, path.coefficients(r, j));
  if (hi == lo) hi = lo + 1;
  const double pad = 0.08 * (hi - lo), top = hi + 2.2 * pad;
  auto plot = RPlot::create();
  const auto [tmin, tmax] = std::ranges::minmax(t);
  plot.lines({tmin, tmax}, {0, 0}, kGrey, 1.0);
  const bool grouped = !path.groups.empty();
  const double span = tmax - tmin > 0 ? tmax - tmin : 1;
  const auto label_end = static_cast<std::size_t>(std::ranges::min_element(path.lambda) - path.lambda.begin());
  const bool label_left = t[label_end] - tmin < tmax - t[label_end];
  std::vector<bool> named(path.group_names.size(), false);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<double> b(k);
    for (std::size_t r = 0; r < k; ++r) b[r] = path.coefficients(r, j);
    const auto color = graphics::class_color(grouped ? path.groups[j] : j);
    if (grouped && !named[path.groups[j]]) {
      plot.line(t, b, path.group_names[path.groups[j]], color, 2.2);
      named[path.groups[j]] = true;
    } else {
      plot.lines(t, b, color, 2.2);
    }
    // Label each line at the least penalized fit.
    if (p <= 12) plot.text(t[label_end] + (label_left ? -1 : 1) * 0.045 * span, b[label_end], path.names[j], color, 10);
  }
  if (grouped) {
    // Entry of each group: first fit (in penalty order) where a member is nonzero.
    std::vector<std::size_t> order(k);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](auto a, auto b) { return path.lambda[a] > path.lambda[b]; });
    for (std::size_t g = 0; g < path.group_names.size(); ++g)
      for (auto r : order) {
        bool on = false;
        for (std::size_t j = 0; j < p; ++j) on = on || (path.groups[j] == g && path.coefficients(r, j) != 0.0);
        if (on) {
          vertical(plot, t[r], lo - pad, hi + pad, faded(graphics::class_color(g), 0.45), 1.2);
          break;
        }
      }
  }
  // Counts of nonzero coefficients along the top: one label where the count changes, kept apart.
  {
    std::vector<std::size_t> along(k);
    std::iota(along.begin(), along.end(), 0);
    std::ranges::stable_sort(along, [&](auto a, auto b) { return t[a] < t[b]; });
    const double gap = 0.045 * std::max(tmax - tmin, 1e-12);
    double last_t = -std::numeric_limits<double>::infinity();
    std::size_t last_count = std::numeric_limits<std::size_t>::max();
    for (auto r : along)
      if (path.nonzero[r] != last_count && t[r] - last_t >= gap) {
        plot.text(t[r], hi + 1.6 * pad, std::to_string(path.nonzero[r]), kInk, 10);
        last_t = t[r], last_count = path.nonzero[r];
      }
  }
  plot.y_limits(lo - pad, grouped ? hi + 5.0 * pad : top);
  plot.x_limits(tmin - (label_left ? 0.12 : 0.02) * span, tmax + (label_left ? 0.02 : 0.12) * span);
  plot.title("Coefficient path")
      .subtitle(grouped ? "numbers on top: nonzero coefficients; vertical lines: a group enters"
                        : "numbers on top: nonzero coefficients")
      .x_label(label).y_label("Coefficient").size(760, 460);
  return plot;
}

// ---------------------------------------------------------------- fused lasso

RPlot plot_fused_lasso(const FusedLassoFit& fit, const std::vector<double>& observed,
                       const std::vector<double>& position) {
  const std::size_t p = fit.coefficients.size();
  if ((!observed.empty() && observed.size() != p) || (!position.empty() && position.size() != p) || p == 0)
    throw std::invalid_argument("plot_fused_lasso: observed values and positions need one entry per coefficient");
  std::vector<double> x(position);
  if (x.empty())
    for (std::size_t j = 0; j < p; ++j) x.push_back(static_cast<double>(j + 1));
  const auto edge = [&](std::size_t j, bool left) {
    if (left) return j == 0 ? x[0] - 0.5 * (p > 1 ? x[1] - x[0] : 1) : 0.5 * (x[j - 1] + x[j]);
    return j + 1 == p ? x[p - 1] + 0.5 * (p > 1 ? x[p - 1] - x[p - 2] : 1) : 0.5 * (x[j] + x[j + 1]);
  };
  double lo = std::ranges::min(fit.coefficients), hi = std::ranges::max(fit.coefficients);
  for (double v : observed) lo = std::min(lo, v), hi = std::max(hi, v);
  if (hi == lo) hi = lo + 1;
  const double pad = 0.08 * (hi - lo);
  auto plot = RPlot::create();
  std::size_t jumps = 0;
  for (std::size_t s = 0; s < fit.segments.size(); ++s) {
    const auto& seg = fit.segments[s];
    if (s > 0) {
      vertical(plot, edge(seg.begin, true), lo - pad, hi + pad, kLight, 1.0);
      ++jumps;
    }
  }
  std::vector<double> sx, sy;
  for (const auto& seg : fit.segments) {
    sx.insert(sx.end(), {edge(seg.begin, true), edge(seg.end - 1, false)});
    sy.insert(sy.end(), {seg.level, seg.level});
  }
  plot.line(sx, sy, "Fused fit", kBlue, 2.8);
  if (!observed.empty()) plot.points(x, observed, "Unpenalized", kRed, 5.0);
  plot.y_limits(lo - pad, hi + pad);
  plot.title("Fused lasso").subtitle(std::format("{} segment{}, {} jump{}", fit.segments.size(),
                                                 fit.segments.size() == 1 ? "" : "s", jumps, jumps == 1 ? "" : "s"))
      .x_label("Position").y_label("Coefficient").size(760, 420);
  return plot;
}

// ---------------------------------------------------------------- graphical lasso

DenseMatrix<double> partial_correlations(const DenseMatrix<double>& precision) {
  const std::size_t p = precision.rows();
  if (precision.cols() != p) throw std::invalid_argument("partial_correlations: the matrix must be square");
  for (std::size_t i = 0; i < p; ++i)
    if (!(precision(i, i) > 0)) throw std::invalid_argument("partial_correlations: diagonal entries must be positive");
  DenseMatrix<double> r(p, p);
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = 0; j < p; ++j)
      r(i, j) = i == j ? 1.0 : -precision(i, j) / std::sqrt(precision(i, i) * precision(j, j));
  return r;
}

namespace {

RPlot glasso_network(const GraphicalLassoResult& fit, const std::vector<std::string>& names) {
  const auto r = partial_correlations(fit.precision);
  auto adj = rows_of(r);
  for (std::size_t i = 0; i < adj.size(); ++i) adj[i][i] = 0;
  return graphics::network_plot(adj, {.labels = names, .layout = graphics::NetworkLayout::circular});
}

} // namespace

RLayout plot_graphical_lasso(const GraphicalLassoResult& fit, const std::vector<std::string>& names) {
  if (names.size() != fit.precision.rows())
    throw std::invalid_argument("plot_graphical_lasso: one name per variable");
  auto net = glasso_network(fit, names);
  net.title("Conditional-dependence graph")
      .subtitle(std::format("{} edges; width: |partial correlation|; blue +, red -", fit.edges.size()));
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, rows_of(partial_correlations(fit.precision)),
                        {.row_labels = names, .col_labels = names,
                         .scale = signed_scale(),
                         .show_values = names.size() <= 8, .color_bar_label = "partial r"});
  heat.title("Partial correlations").subtitle("zero: conditionally independent; blue +, red -").x_label("").y_label("");
  auto layout = RLayout::create(1, 2);
  layout.add(net).add(heat).size(1100, 500).fit_panels();
  return layout;
}

std::vector<GraphicalLassoResult> graphical_lasso_path(const DenseMatrix<double>& covariance,
                                                       const std::vector<double>& penalties) {
  std::vector<GraphicalLassoResult> out;
  out.reserve(penalties.size());
  for (double rho : penalties) out.push_back(graphical_lasso(covariance, rho));
  return out;
}

RLayout plot_graphical_lasso_path(const std::vector<double>& penalties, const std::vector<GraphicalLassoResult>& fits,
                                  const std::vector<std::string>& names) {
  if (fits.empty() || fits.size() != penalties.size())
    throw std::invalid_argument("plot_graphical_lasso_path: one fit per penalty");
  for (const auto& f : fits)
    if (f.precision.rows() != names.size()) throw std::invalid_argument("plot_graphical_lasso_path: one name per variable");
  std::vector<std::size_t> order(fits.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](auto a, auto b) { return penalties[a] < penalties[b]; });
  const std::size_t shown = std::min<std::size_t>(4, fits.size());
  std::vector<std::size_t> pick;
  for (std::size_t s = 0; s < shown; ++s)
    pick.push_back(order[shown == 1 ? 0 : s * (fits.size() - 1) / (shown - 1)]);
  std::vector<double> x, e;
  for (auto i : order) x.push_back(penalties[i]), e.push_back(static_cast<double>(fits[i].edges.size()));
  auto count = RPlot::create();
  count.line(x, e, "", kBlue, 2.2).points(x, e, kBlue, 5.0);
  for (auto i : pick) count.points({penalties[i]}, {static_cast<double>(fits[i].edges.size())}, kRed, 8.0);
  count.y_limits(0, std::max(1.0, 1.1 * std::ranges::max(e)));
  count.title("Edges by penalty").subtitle("red: networks drawn").x_label("Penalty").y_label("Edges");
  auto layout = RLayout::create(1, shown + 1);
  for (auto i : pick) {
    auto net = glasso_network(fits[i], names);
    net.title(std::format("penalty {}", short_value(penalties[i])))
        .subtitle(std::format("{} edges", fits[i].edges.size()));
    layout.add(net);
  }
  layout.add(count).size(330 * (shown + 1), 380).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- knockoffs

RPlot plot_knockoff_statistics(const KnockoffFilterResult& result, const std::vector<std::string>& names, double fdr) {
  const std::size_t p = result.statistics.size();
  if (!names.empty() && names.size() != p)
    throw std::invalid_argument("plot_knockoff_statistics: one name per statistic");
  std::vector<double> sx, sw, ox, ow;
  std::vector<bool> chosen(p, false);
  for (auto j : result.selected)
    if (j < p) chosen[j] = true;
  for (std::size_t j = 0; j < p; ++j) {
    (chosen[j] ? sx : ox).push_back(static_cast<double>(j + 1));
    (chosen[j] ? sw : ow).push_back(result.statistics[j]);
  }
  auto plot = RPlot::create();
  plot.lines({0.5, p + 0.5}, {0, 0}, kGrey, 1.0);
  const bool finite = std::isfinite(result.threshold);
  if (finite) {
    plot.line({0.5, p + 0.5}, {result.threshold, result.threshold}, "Threshold T", kInk, 1.4);
    plot.line({0.5, p + 0.5}, {-result.threshold, -result.threshold}, "-T (false-selection count)", kGrey, 1.2);
  }
  some_points(plot, ox, ow, kPoint, 6.0, "Not selected");
  some_points(plot, sx, sw, kRed, 7.0, "Selected");
  if (!names.empty() && p <= 30) {
    std::vector<double> ticks;
    for (std::size_t j = 0; j < p; ++j) ticks.push_back(static_cast<double>(j + 1));
    plot.x_ticks(ticks, names);
  }
  const auto [wlo, whi] = std::ranges::minmax(result.statistics);
  const double tw = finite ? std::max(std::abs(whi), result.threshold) : std::abs(whi);
  const double lw = std::min({wlo, finite ? -result.threshold : 0.0, 0.0});
  const double range = std::max(tw - lw, 1e-12);
  plot.x_limits(0.5, p + 0.5).y_limits(lw - 0.08 * range, tw + 0.45 * range);
  plot.title("Knockoff statistics")
      .subtitle(finite ? std::format("target FDR {}; threshold {}; {} selected", graphics::format_value(fdr, 3),
                                     short_value(result.threshold), result.selected.size())
                       : std::format("target FDR {}; no threshold reached; 0 selected", graphics::format_value(fdr, 3)))
      .x_label("Predictor").y_label("W (original vs knockoff)").size(760, 440);
  return plot;
}

// ---------------------------------------------------------------- covariance shrinkage

RLayout plot_covariance_shrinkage(const std::vector<NamedCovariance>& estimates, const std::vector<std::string>& names) {
  if (estimates.empty()) throw std::invalid_argument("plot_covariance_shrinkage: no estimates");
  const std::size_t p = estimates.front().covariance.rows();
  for (const auto& e : estimates)
    if (e.covariance.rows() != p || e.covariance.cols() != p)
      throw std::invalid_argument("plot_covariance_shrinkage: estimates must be square and the same size");
  if (!names.empty() && names.size() != p) throw std::invalid_argument("plot_covariance_shrinkage: one name per variable");
  auto spectrum = RPlot::create();
  std::vector<double> rank(p);
  std::iota(rank.begin(), rank.end(), 1.0);
  std::vector<std::vector<double>> spectra;
  double top = 0, second = 0;
  for (const auto& e : estimates) {
    auto values = linalg::symmetric_eigen(e.covariance).eigenvalues;
    for (auto& v : values) v = std::max(0.0, v);
    top = std::max(top, values.front());
    if (p > 1) second = std::max(second, values[1]);
    spectra.push_back(std::move(values));
  }
  // A dominant leading eigenvalue would flatten the rest, which are the ones shrinkage changes:
  // clip the axis and report the leading values in the subtitle.
  const bool clip = p > 2 && top > 5 * second;
  const double cap = clip ? 1.6 * second : 1.08 * top;
  std::string leading;
  for (std::size_t k = 0; k < estimates.size(); ++k) {
    const auto color = graphics::class_color(k);
    std::vector<double> rx, ry;
    for (std::size_t j = 0; j < p; ++j)
      if (spectra[k][j] <= cap) rx.push_back(rank[j]), ry.push_back(spectra[k][j]);
    if (clip) leading += std::format("{}{} {}", k ? ", " : "", estimates[k].name, short_value(spectra[k].front()));
    if (!rx.empty()) spectrum.line(rx, ry, estimates[k].name, color, 2.2).points(rx, ry, color, 4.5);
  }
  if (clip) spectrum.text(1.0, 1.05 * cap, "off scale", kInk, 10);
  spectrum.y_limits(0, clip ? 1.25 * cap : cap);
  spectrum.title("Eigenvalues")
      .subtitle(clip ? std::format("largest off scale: {}", leading) : "shrinkage pulls them toward their mean")
      .x_label("Rank").y_label("Eigenvalue");
  const auto& last = estimates.back();
  std::vector<std::vector<double>> r(p, std::vector<double>(p));
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = 0; j < p; ++j)
      r[i][j] = last.covariance(i, j) / std::sqrt(last.covariance(i, i) * last.covariance(j, j));
  auto heat = RPlot::create();
  const auto labels = names.empty() ? numbered(p) : names;
  graphics::add_heatmap(heat, r, {.row_labels = labels, .col_labels = labels,
                                  .scale = signed_scale(),
                                  .show_values = p <= 6, .color_bar_label = "correlation"});
  heat.title(std::format("{} correlations", last.name)).subtitle("blue +, red -").x_label("").y_label("");
  auto layout = RLayout::create(1, 2);
  layout.add(spectrum).add(heat).size(1100, 470).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- partial least squares

std::vector<double> vip_scores(const SIMPLSFit& fit, std::optional<std::size_t> count) {
  const std::size_t a = count.value_or(fit.components()), p = fit.score_weights.rows();
  if (a == 0 || a > fit.components()) throw std::invalid_argument("vip_scores: component count out of range");
  // Unit-norm scores: the response sum of squares explained by component k is |y_loadings(:,k)|^2.
  std::vector<double> ss(a, 0.0);
  for (std::size_t k = 0; k < a; ++k)
    for (std::size_t m = 0; m < fit.y_loadings.rows(); ++m) ss[k] += fit.y_loadings(m, k) * fit.y_loadings(m, k);
  const double total = std::accumulate(ss.begin(), ss.end(), 0.0);
  std::vector<double> v(p, 0.0);
  for (std::size_t k = 0; k < a; ++k) {
    double norm = 0;
    for (std::size_t j = 0; j < p; ++j) norm += fit.score_weights(j, k) * fit.score_weights(j, k);
    norm = std::sqrt(norm);
    if (norm == 0) continue;
    for (std::size_t j = 0; j < p; ++j) {
      const double w = fit.score_weights(j, k) / norm;
      v[j] += ss[k] * w * w;
    }
  }
  for (auto& x : v) x = total > 0 ? std::sqrt(static_cast<double>(p) * x / total) : 0.0;
  return v;
}

RLayout plot_pls(const SIMPLSFit& fit, const std::vector<std::string>& predictor_names,
                 const std::vector<double>& held_out_error) {
  const std::size_t p = fit.score_weights.rows();
  if (predictor_names.size() != p) throw std::invalid_argument("plot_pls: one name per predictor");
  const std::size_t c2 = std::min<std::size_t>(2, fit.components());
  std::vector<double> t1(fit.scores.rows()), t2(fit.scores.rows(), 0.0), l1(p), l2(p, 0.0);
  for (std::size_t i = 0; i < t1.size(); ++i) t1[i] = fit.scores(i, 0), t2[i] = c2 > 1 ? fit.scores(i, 1) : 0.0;
  for (std::size_t j = 0; j < p; ++j) l1[j] = fit.x_loadings(j, 0), l2[j] = c2 > 1 ? fit.x_loadings(j, 1) : 0.0;
  auto scores = RPlot::create();
  scores.points(t1, t2, kPoint, 5.0);
  scores.title("Scores").x_label("Component 1").y_label(c2 > 1 ? "Component 2" : "(one component)");
  auto loadings = RPlot::create();
  const double reach = std::max({std::ranges::max(l1), -std::ranges::min(l1), std::ranges::max(l2), -std::ranges::min(l2), 1e-12});
  for (std::size_t j = 0; j < p; ++j) {
    loadings.segments({0.0}, {0.0}, {l1[j]}, {l2[j]}, kBlue, 1.8);
    loadings.text(l1[j], l2[j] + 0.06 * reach, predictor_names[j], kInk, 10);
  }
  loadings.x_limits(-1.25 * reach, 1.25 * reach).y_limits(-1.25 * reach, 1.25 * reach);
  loadings.title("Predictor loadings").x_label("Component 1").y_label(c2 > 1 ? "Component 2" : "");
  const auto vip = vip_scores(fit);
  auto importance = RPlot::create();
  std::vector<double> pos(p);
  std::iota(pos.begin(), pos.end(), 1.0);
  for (std::size_t j = 0; j < p; ++j)
    importance.rectangles({pos[j] - 0.35}, {0.0}, {pos[j] + 0.35}, {vip[j]}, "", vip[j] >= 1 ? kBlue : kLight);
  importance.lines({0.5, p + 0.5}, {1, 1}, kRed, 1.4);
  importance.x_ticks(pos, predictor_names).x_limits(0.5, p + 0.5)
      .y_limits(0, 1.1 * std::max(1.0, std::ranges::max(vip)));
  importance.title("Variable importance (VIP)").subtitle("above 1 (red line): important").x_label("Predictor").y_label("VIP");
  auto layout = RLayout::create(held_out_error.empty() ? 1 : 2, held_out_error.empty() ? 3 : 2);
  layout.add(scores).add(loadings);
  if (!held_out_error.empty()) {
    std::vector<double> k(held_out_error.size());
    std::iota(k.begin(), k.end(), 0.0);
    const auto best = static_cast<std::size_t>(std::ranges::min_element(held_out_error) - held_out_error.begin());
    auto cv = RPlot::create();
    cv.line(k, held_out_error, "", kBlue, 2.2).points(k, held_out_error, kBlue, 5.0)
        .points({k[best]}, {held_out_error[best]}, kRed, 8.0);
    std::vector<std::string> labels;
    for (double v : k) labels.push_back(std::format("{:.0f}", v));
    cv.x_ticks(k, labels);
    cv.title("Held-out error").subtitle(std::format("lowest at {} components", best))
        .x_label("Components").y_label("Mean squared error");
    layout.add(cv);
  }
  layout.add(importance).size(held_out_error.empty() ? 1200 : 1000, held_out_error.empty() ? 420 : 820).fit_panels();
  return layout;
}

} // namespace datamunge::stats
