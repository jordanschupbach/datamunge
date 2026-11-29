/// @file bart_plots.cpp
/// @brief Residual-SD, tree-size, variable-inclusion and partial-dependence figures for BART.

#include <datamunge/stats/bart_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

double quantile_of(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto i = static_cast<std::size_t>(pos);
  return i + 1 < v.size() ? v[i] + (pos - static_cast<double>(i)) * (v[i + 1] - v[i]) : v[i];
}

} // namespace

RLayout plot_bart(const BART& model, const linalg::DenseMatrix<double>& x, const std::vector<std::string>& names,
                  const std::vector<std::size_t>& dependence, std::size_t grid_points) {
  const std::size_t p = x.cols();
  if (names.size() != p) throw std::invalid_argument("plot_bart: one name per predictor");
  if (grid_points < 2) throw std::invalid_argument("plot_bart: need at least 2 grid points");
  for (auto j : dependence)
    if (j >= p) throw std::invalid_argument("plot_bart: predictor index out of range");
  const auto splits = model.variable_split_counts();
  if (splits.cols() != p) throw std::invalid_argument("plot_bart: x does not match the model's predictors");
  const std::size_t panels = 3 + dependence.size(), cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);

  // Residual SD.
  const auto& sigma = model.noise_sd_draws();
  {
    const auto [lo, hi] = std::ranges::minmax(sigma);
    const std::size_t bins = 25;
    const double width = hi > lo ? (hi - lo) / bins : 1.0;
    std::vector<double> c(bins, 0.0);
    for (double s : sigma) c[std::min(bins - 1, static_cast<std::size_t>((s - lo) / width))] += 1.0 / (static_cast<double>(sigma.size()) * width);
    auto pl = RPlot::create();
    for (std::size_t b = 0; b < bins; ++b) {
      const double a = lo + width * static_cast<double>(b), e = a + width;
      if (c[b] > 0) pl.polygon({a, e, e, a}, {0, 0, c[b], c[b]}, RGBA{147, 197, 253}, true);
    }
    const double mean = std::accumulate(sigma.begin(), sigma.end(), 0.0) / static_cast<double>(sigma.size());
    pl.abline_v(mean, kInk, 1.5);
    pl.title("Residual SD")
        .subtitle(std::format("mean {:.3g}; 95% interval [{:.3g}, {:.3g}]; {} draws", mean, quantile_of(sigma, 0.025),
                              quantile_of(sigma, 0.975), sigma.size()))
        .x_label("σ")
        .y_label("Posterior density")
        .y_limits(0, *std::ranges::max_element(c) * 1.15);
    layout.add(pl);
  }

  // Tree sizes.
  {
    std::map<std::size_t, double> share;
    double total = 0, leaves = 0;
    for (const auto& draw : model.tree_leaf_counts())
      for (auto l : draw) share[l] += 1, total += 1, leaves += static_cast<double>(l);
    std::vector<double> x0, y0, x1, y1;
    double top = 0;
    for (auto& [l, c] : share) {
      c /= total;
      x0.push_back(static_cast<double>(l)), x1.push_back(static_cast<double>(l)), y0.push_back(0), y1.push_back(c);
      top = std::max(top, c);
    }
    auto pl = RPlot::create();
    pl.segments(x0, y0, x1, y1, kBlue, 14.0);
    pl.title("Tree size")
        .subtitle(std::format("mean {:.2f} leaves per tree", leaves / total))
        .x_label("Leaves")
        .y_label("Share of trees")
        .x_limits(0.3, static_cast<double>(share.rbegin()->first) + 0.7)
        .y_limits(0, top * 1.15);
    layout.add(pl);
  }

  // Variable inclusion proportions.
  {
    std::vector<std::vector<double>> prop(p);
    for (std::size_t d = 0; d < splits.rows(); ++d) {
      double t = 0;
      for (std::size_t j = 0; j < p; ++j) t += splits(d, j);
      if (t > 0)
        for (std::size_t j = 0; j < p; ++j) prop[j].push_back(splits(d, j) / t);
    }
    std::vector<double> y, m, lo, hi;
    std::vector<std::string> labels(p);
    for (std::size_t j = 0; j < p; ++j) {
      const double r = static_cast<double>(p - 1 - j);
      labels[p - 1 - j] = names[j];
      y.push_back(r);
      if (prop[j].empty()) {
        m.push_back(0), lo.push_back(0), hi.push_back(0);
        continue;
      }
      m.push_back(std::accumulate(prop[j].begin(), prop[j].end(), 0.0) / static_cast<double>(prop[j].size()));
      lo.push_back(quantile_of(prop[j], 0.025)), hi.push_back(quantile_of(prop[j], 0.975));
    }
    auto pl = RPlot::create();
    pl.abline_v(1.0 / static_cast<double>(p), kRed, 1.0);
    pl.segments(lo, y, hi, y, kBlue, 2.0).points(m, y, kInk, 5);
    pl.y_tick_labels(labels);
    pl.title("Variable inclusion")
        .subtitle("share of splits: mean, 95% interval; red: 1 / p")
        .x_label("Inclusion proportion")
        .y_label("")
        .x_limits(0, std::min(1.0, *std::ranges::max_element(hi) * 1.15 + 0.02))
        .y_limits(-0.6, static_cast<double>(p) - 0.4);
    layout.add(pl);
  }

  // Partial dependence.
  for (auto j : dependence) {
    std::set<double> distinct;
    for (std::size_t i = 0; i < x.rows(); ++i) distinct.insert(x(i, j));
    std::vector<double> grid;
    if (distinct.size() <= grid_points) {
      grid.assign(distinct.begin(), distinct.end());
    } else {
      grid = linspace(*distinct.begin(), *distinct.rbegin(), grid_points);
    }
    const std::size_t n = x.rows(), g = grid.size();
    linalg::DenseMatrix<double> query(n * g, p);
    for (std::size_t k = 0; k < g; ++k)
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < p; ++c) query(k * n + i, c) = c == j ? grid[k] : x(i, c);
    const auto draws = model.posterior_draws(query);
    std::vector<double> mean(g), lo(g), hi(g);
    for (std::size_t k = 0; k < g; ++k) {
      std::vector<double> pd(draws.rows(), 0.0);
      for (std::size_t d = 0; d < draws.rows(); ++d) {
        for (std::size_t i = 0; i < n; ++i) pd[d] += draws(d, k * n + i);
        pd[d] /= static_cast<double>(n);
      }
      mean[k] = std::accumulate(pd.begin(), pd.end(), 0.0) / static_cast<double>(pd.size());
      lo[k] = quantile_of(pd, 0.025), hi[k] = quantile_of(pd, 0.975);
    }
    auto pl = RPlot::create();
    if (g > 2 && distinct.size() > grid_points) {
      std::vector<double> px = grid, py = lo;
      for (std::size_t k = g; k-- > 0;) px.push_back(grid[k]), py.push_back(hi[k]);
      pl.polygon(px, py, RGBA{147, 197, 253, 0.45}, true);
      pl.lines(grid, mean, kBlue, 2.0);
    } else {
      pl.segments(grid, lo, grid, hi, kBlue, 3.0).points(grid, mean, kInk, 6);
    }
    const double a = *std::ranges::min_element(lo), b = *std::ranges::max_element(hi);
    pl.title(std::format("Partial dependence: {}", names[j]))
        .subtitle(std::format("posterior mean and 95% band; range of the mean {:.3g}",
                              *std::ranges::max_element(mean) - *std::ranges::min_element(mean)))
        .x_label(names[j])
        .y_label("Average prediction")
        .y_limits(a - 0.08 * (b - a), b + 0.15 * (b - a));
    layout.add(pl);
  }
  layout.size(static_cast<int>(420 * cols), static_cast<int>(380 * rows + 40)).fit_panels();
  return layout;
}

} // namespace datamunge::stats
