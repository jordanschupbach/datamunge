/// @file dependence_plots.cpp
/// @brief Correlation heatmap, partial-correlation network and distance-correlation matrix.

#include <datamunge/stats/dependence_plots.hpp>

#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/distance_correlation.hpp>
#include <datamunge/stats/partial_correlation.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

std::vector<std::string> check_columns(const std::vector<std::vector<double>>& c, const std::vector<std::string>& names,
                                       std::size_t min_n, const char* who) {
  if (c.size() < 2) throw std::invalid_argument(std::format("{}: need at least 2 variables", who));
  const std::size_t n = c[0].size();
  if (n < min_n) throw std::invalid_argument(std::format("{}: need at least {} observations", who, min_n));
  for (const auto& v : c) {
    if (v.size() != n) throw std::invalid_argument(std::format("{}: variables must have equal lengths", who));
    if (std::ranges::all_of(v, [&](double x) { return x == v[0]; })) throw std::invalid_argument(std::format("{}: constant variable", who));
  }
  if (!names.empty() && names.size() != c.size()) throw std::invalid_argument(std::format("{}: one name per variable", who));
  std::vector<std::string> out = names;
  if (out.empty())
    for (std::size_t i = 0; i < c.size(); ++i) out.push_back(std::format("X{}", i + 1));
  return out;
}

double pearson(const std::vector<double>& x, const std::vector<double>& y) {
  const double n = static_cast<double>(x.size());
  double mx = 0, my = 0;
  for (std::size_t i = 0; i < x.size(); ++i) mx += x[i] / n, my += y[i] / n;
  double sxy = 0, sxx = 0, syy = 0;
  for (std::size_t i = 0; i < x.size(); ++i) sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx), syy += (y[i] - my) * (y[i] - my);
  return sxy / std::sqrt(sxx * syy);
}

RGBA blend(RGBA base, double s) {
  return RGBA{static_cast<std::uint8_t>(255 + s * (base.r - 255.0)), static_cast<std::uint8_t>(255 + s * (base.g - 255.0)),
              static_cast<std::uint8_t>(255 + s * (base.b - 255.0))};
}

void cell(RPlot& p, double x0, double y0, RGBA fill) { p.polygon({x0, x0 + 1, x0 + 1, x0}, {y0, y0, y0 + 1, y0 + 1}, fill, true); }

/// Grid frame: variable names on the diagonal, no axes.
void grid_frame(RPlot& p, const std::vector<std::string>& names) {
  const double k = static_cast<double>(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    const double x0 = static_cast<double>(i), y0 = k - 1 - static_cast<double>(i);
    cell(p, x0, y0, RGBA{241, 245, 249});
    p.text(x0 + 0.5, y0 + 0.45, names[i], kInk, 12);
  }
  p.x_label("").y_label("").x_limits(0, k).y_limits(0, k).aspect(1.0).hide_axes().show_grid(false);
}

/// Holm-adjusted p-values.
std::vector<double> holm(const std::vector<double>& p) {
  std::vector<std::size_t> o(p.size());
  for (std::size_t i = 0; i < o.size(); ++i) o[i] = i;
  std::ranges::sort(o, [&](std::size_t a, std::size_t b) { return p[a] < p[b]; });
  std::vector<double> out(p.size());
  double run = 0;
  for (std::size_t r = 0; r < o.size(); ++r) {
    run = std::max(run, std::min(1.0, static_cast<double>(p.size() - r) * p[o[r]]));
    out[o[r]] = run;
  }
  return out;
}

} // namespace

RPlot plot_correlation_matrix(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                              double confidence) {
  const auto nm = check_columns(columns, names, 4, "plot_correlation_matrix");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_correlation_matrix: confidence must lie in (0, 1)");
  const std::size_t k = columns.size(), n = columns[0].size();
  const double z = random::normal_quantile(0.5 + confidence / 2), se = 1 / std::sqrt(static_cast<double>(n) - 3);
  auto p = RPlot::create();
  std::size_t excl = 0, pairs = 0;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      const double r = pearson(columns[i], columns[j]);
      const double lo = std::tanh(std::atanh(r) - z * se), hi = std::tanh(std::atanh(r) + z * se);
      const bool sig = lo > 0 || hi < 0;
      excl += sig, ++pairs;
      const double s = std::abs(r) * (sig ? 0.9 : 0.35);
      const double x0 = static_cast<double>(j), y0 = static_cast<double>(k - 1 - i);
      cell(p, x0, y0, blend(r >= 0 ? kBlue : kRed, s));
      const RGBA ink = s > 0.55 ? RGBA{255, 255, 255} : kInk;
      p.text(x0 + 0.5, y0 + 0.58, std::format("{:.2f}", r), ink, 13);
      p.text(x0 + 0.5, y0 + 0.3, std::format("[{:.2f}, {:.2f}]", lo, hi), ink, 9);
    }
  grid_frame(p, nm);
  p.title("Correlation matrix")
      .subtitle(std::format("Pearson r with {:.0f}% Fisher-z intervals; {} of {} exclude 0 (unadjusted); n = {}", 100 * confidence, excl,
                            pairs, n));
  return p;
}

RPlot plot_partial_correlation_network(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                                       double alpha) {
  const auto nm = check_columns(columns, names, 4, "plot_partial_correlation_network");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_partial_correlation_network: alpha must lie in (0, 1)");
  const std::size_t k = columns.size(), n = columns[0].size();
  if (n <= k) throw std::invalid_argument("plot_partial_correlation_network: need more observations than variables");
  linalg::DenseMatrix<double> cov(k, k);
  std::vector<double> mean(k, 0.0);
  for (std::size_t a = 0; a < k; ++a)
    for (double v : columns[a]) mean[a] += v / static_cast<double>(n);
  for (std::size_t a = 0; a < k; ++a)
    for (std::size_t b = 0; b < k; ++b) {
      double s = 0;
      for (std::size_t t = 0; t < n; ++t) s += (columns[a][t] - mean[a]) * (columns[b][t] - mean[b]);
      cov(a, b) = s / static_cast<double>(n - 1);
    }
  const auto pc = partial_correlation_matrix(cov, n);
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  std::vector<double> pv;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = i + 1; j < k; ++j) pairs.push_back({i, j}), pv.push_back(pc.partial_p_value(i, j));
  const auto adj = holm(pv);
  std::vector<double> x(k), y(k);
  for (std::size_t i = 0; i < k; ++i) {
    const double a = std::numbers::pi / 2 - 2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(k);
    x[i] = std::cos(a), y[i] = std::sin(a);
  }
  auto p = RPlot::create();
  std::size_t edges = 0;
  for (std::size_t e = 0; e < pairs.size(); ++e) {
    if (adj[e] >= alpha) continue;
    const auto [i, j] = pairs[e];
    const double r = pc.partial(i, j);
    p.segments({x[i]}, {y[i]}, {x[j]}, {y[j]}, r >= 0 ? kBlue : kRed, 1.0 + 12.0 * std::abs(r));
    ++edges;
  }
  for (std::size_t e = 0; e < pairs.size(); ++e) {
    if (adj[e] >= alpha) continue;
    const auto [i, j] = pairs[e];
    const double dx = x[j] - x[i], dy = y[j] - y[i], len = std::hypot(dx, dy);
    p.text(x[i] + 0.42 * dx - 0.12 * dy / len, y[i] + 0.42 * dy + 0.12 * dx / len - 0.03, std::format("{:.2f}", pc.partial(i, j)), kInk, 11);
  }
  for (std::size_t i = 0; i < k; ++i) {
    p.points({x[i]}, {y[i]}, RGBA{241, 245, 249}, 20);
    p.text(x[i], y[i] - 0.03, nm[i], kInk, 12);
  }
  p.title("Partial-correlation network")
      .subtitle(std::format("edges: Holm-adjusted p < {:g} for r given all others; {} of {} pairs", alpha, edges, pairs.size()))
      .x_label("")
      .y_label("")
      .x_limits(-1.35, 1.35)
      .y_limits(-1.3, 1.3)
      .aspect(1.0)
      .hide_axes()
      .show_grid(false);
  return p;
}

RPlot plot_distance_correlation_matrix(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                                       double alpha) {
  const auto nm = check_columns(columns, names, 4, "plot_distance_correlation_matrix");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_distance_correlation_matrix: alpha must lie in (0, 1)");
  const std::size_t k = columns.size();
  struct Cell {
    std::size_t i, j;
    double dcor, r, p;
  };
  std::vector<Cell> cells;
  std::vector<double> pv;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      const auto d = distance_correlation(columns[i], columns[j]);
      cells.push_back({i, j, d.dcor, std::abs(pearson(columns[i], columns[j])), d.t_p_value});
      pv.push_back(d.t_p_value);
    }
  const auto adj = holm(pv);
  auto p = RPlot::create();
  const RGBA teal{8, 145, 178}, grey{71, 85, 105};
  for (std::size_t c = 0; c < cells.size(); ++c) {
    const auto& e = cells[c];
    // Lower triangle: distance correlation.
    double x0 = static_cast<double>(e.j), y0 = static_cast<double>(k - 1 - e.i);
    cell(p, x0, y0, blend(teal, 0.9 * e.dcor));
    p.text(x0 + 0.5, y0 + 0.42, std::format("{:.2f}{}", e.dcor, adj[c] < alpha ? "*" : ""), e.dcor > 0.6 ? RGBA{255, 255, 255} : kInk, 13);
    // Upper triangle: |Pearson r|.
    x0 = static_cast<double>(e.i), y0 = static_cast<double>(k - 1 - e.j);
    cell(p, x0, y0, blend(grey, 0.9 * e.r));
    p.text(x0 + 0.5, y0 + 0.42, std::format("{:.2f}", e.r), e.r > 0.6 ? RGBA{255, 255, 255} : kInk, 13);
  }
  grid_frame(p, nm);
  p.title("Distance correlation")
      .subtitle(std::format("lower: distance correlation (* Holm p < {:g}); upper: |Pearson r|", alpha));
  return p;
}

} // namespace datamunge::stats
