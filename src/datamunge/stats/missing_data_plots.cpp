/// @file missing_data_plots.cpp
/// @brief Missingness pattern matrix and observed-against-imputed densities.

#include <datamunge/stats/missing_data_plots.hpp>

#include <datamunge/stats/kernel_density.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

double silverman(std::vector<double> v) {
  const double n = static_cast<double>(v.size());
  double m = 0;
  for (double x : v) m += x / n;
  double ss = 0;
  for (double x : v) ss += (x - m) * (x - m);
  const double sd = std::sqrt(ss / std::max(1.0, n - 1));
  std::ranges::sort(v);
  const auto q = [&](double p) {
    const double h = (n - 1) * p;
    const auto lo = static_cast<std::size_t>(std::floor(h));
    const auto hi = std::min(v.size() - 1, lo + 1);
    return v[lo] + (h - static_cast<double>(lo)) * (v[hi] - v[lo]);
  };
  double s = std::min(sd, (q(0.75) - q(0.25)) / 1.34);
  if (!(s > 0)) s = sd > 0 ? sd : 1.0;
  return 0.9 * s * std::pow(n, -0.2);
}

} // namespace

RPlot plot_missing_pattern(const linalg::DenseMatrix<double>& data, const std::vector<std::string>& names) {
  if (data.rows() == 0 || data.cols() == 0) throw std::invalid_argument("plot_missing_pattern: empty data");
  auto pats = missing_patterns(data);
  const auto nmiss = [](const MissingPattern& m) { return std::ranges::count(m.observed, false); };
  std::ranges::stable_sort(pats, [&](const MissingPattern& a, const MissingPattern& b) {
    if (a.rows.size() != b.rows.size()) return a.rows.size() > b.rows.size();
    return nmiss(a) < nmiss(b);
  });
  const std::size_t p = data.cols(), n = data.rows();
  if (!names.empty() && names.size() != p) throw std::invalid_argument("plot_missing_pattern: one name per column");
  std::vector<std::size_t> miss(p, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) miss[j] += std::isnan(data(i, j));
  std::vector<std::size_t> order(p);
  for (std::size_t j = 0; j < p; ++j) order[j] = j;
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return miss[a] < miss[b]; });
  auto plot = RPlot::create();
  const double k = static_cast<double>(pats.size());
  std::vector<double> yt, xt;
  std::vector<std::string> yl, xl;
  std::size_t complete = 0, cells = 0;
  for (std::size_t r = 0; r < pats.size(); ++r) {
    const double y0 = k - 1 - static_cast<double>(r);
    std::size_t nm = 0;
    for (std::size_t c = 0; c < p; ++c) {
      const bool m = !pats[r].observed[order[c]];
      nm += m;
      const double x0 = static_cast<double>(c);
      plot.polygon({x0 + 0.04, x0 + 0.96, x0 + 0.96, x0 + 0.04}, {y0 + 0.06, y0 + 0.06, y0 + 0.94, y0 + 0.94},
                   m ? RGBA{220, 38, 38, 0.85} : RGBA{37, 99, 235, 0.75}, true);
    }
    if (nm == 0) complete = pats[r].rows.size();
    cells += nm * pats[r].rows.size();
    yt.insert(yt.begin(), y0 + 0.5), yl.insert(yl.begin(), std::format("{} rows, {} missing", pats[r].rows.size(), nm));
  }
  for (std::size_t c = 0; c < p; ++c) {
    xt.push_back(static_cast<double>(c) + 0.5);
    xl.push_back(std::format("{} ({})", names.empty() ? std::format("V{}", order[c] + 1) : names[order[c]], miss[order[c]]));
  }
  plot.x_ticks(xt, xl).y_ticks(yt, yl).show_grid(false).margins(150, 24, 72, 72);
  plot.title("Missingness patterns")
      .subtitle(std::format("{} patterns; {} of {} rows complete; {:.1f}% of cells missing", pats.size(), complete, n,
                            100.0 * static_cast<double>(cells) / static_cast<double>(n * p)))
      .x_label("Variable (missing count); blue observed, red missing")
      .y_label("")
      .x_limits(0, static_cast<double>(p))
      .y_limits(0, k);
  return plot;
}

RPlot plot_imputed_distributions(const linalg::DenseMatrix<double>& data, const MiceResult& result, std::size_t column,
                                 const std::string& name) {
  if (column >= data.cols()) throw std::invalid_argument("plot_imputed_distributions: column out of range");
  std::vector<double> obs;
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < data.rows(); ++i) {
    if (std::isnan(data(i, column))) rows.push_back(i);
    else obs.push_back(data(i, column));
  }
  if (rows.empty()) throw std::invalid_argument("plot_imputed_distributions: the column has no missing values");
  if (obs.size() < 2) throw std::invalid_argument("plot_imputed_distributions: need at least 2 observed values");
  if (result.completed.empty()) throw std::invalid_argument("plot_imputed_distributions: no completed datasets");
  std::vector<std::vector<double>> imp;
  for (const auto& c : result.completed) {
    if (c.rows() != data.rows() || c.cols() != data.cols())
      throw std::invalid_argument("plot_imputed_distributions: completed data of the wrong shape");
    std::vector<double> v;
    for (auto i : rows) v.push_back(c(i, column));
    imp.push_back(std::move(v));
  }
  double lo = *std::ranges::min_element(obs), hi = *std::ranges::max_element(obs);
  for (const auto& v : imp) lo = std::min(lo, *std::ranges::min_element(v)), hi = std::max(hi, *std::ranges::max_element(v));
  const double pad = 0.08 * (hi - lo);
  const auto grid = linspace(lo - pad, hi + pad, 300);
  auto p = RPlot::create();
  double ymax = 0;
  const auto curve = [&](const std::vector<double>& v) {
    GaussianKernelDensity k(v, v.size() > 1 ? silverman(v) : 0.1 * (hi - lo + 1));
    std::vector<double> y;
    for (double g : grid) y.push_back(k.density(g)), ymax = std::max(ymax, y.back());
    return y;
  };
  double imp_mean = 0, obs_mean = 0;
  std::size_t below = 0;
  for (std::size_t m = 0; m < imp.size(); ++m) {
    p.lines(grid, curve(imp[m]), m == 0 ? "imputed (one curve per dataset)" : "", RGBA{220, 38, 38, 0.6}, 1.3);
    for (double v : imp[m]) imp_mean += v / static_cast<double>(imp[m].size() * imp.size()), below += v < *std::ranges::min_element(obs);
  }
  for (double v : obs) obs_mean += v / static_cast<double>(obs.size());
  p.lines(grid, curve(obs), "observed", kBlue, 2.6);
  // Strips: observed at -0.06 ymax, imputed (first dataset) at -0.13 ymax.
  p.points(obs, std::vector<double>(obs.size(), -0.06 * ymax), RGBA{37, 99, 235, 0.35}, 2.5);
  p.points(imp[0], std::vector<double>(imp[0].size(), -0.13 * ymax), RGBA{220, 38, 38, 0.35}, 2.5);
  const std::string nm = name.empty() ? std::format("column {}", column + 1) : name;
  std::string sub = std::format("means: observed {:.3g}, imputed {:.3g} ({} × {})", obs_mean, imp_mean, rows.size(), imp.size());
  if (below > 0) sub += std::format("; {} below observed min", below);
  p.title("Observed and imputed " + nm)
      .subtitle(sub)
      .x_label(nm)
      .y_label("Density")
      .x_limits(lo - pad, hi + pad)
      .y_limits(-0.18 * ymax, 1.3 * ymax);
  return p;
}

} // namespace datamunge::stats
