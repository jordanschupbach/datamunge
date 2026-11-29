/// @file weak_iv_plots.cpp
/// @brief First stage and Anderson–Rubin p-value function.

#include <datamunge/causal/weak_iv_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
/// @brief Dense double matrix used for the instruments and regressors.
using Matrix = linalg::DenseMatrix<double>;
using namespace stats::plot_detail;

/// @brief Helpers private to this file.
namespace {

/// Residuals of each column of `ys` after least-squares projection on the columns of `x`.
std::vector<std::vector<double>> residualize(const std::vector<std::vector<double>>& ys, const std::vector<std::vector<double>>& x) {
  const std::size_t k = x.size();
  if (k == 0) return ys;
  const std::size_t n = x[0].size();
  std::vector<std::vector<double>> a(k, std::vector<double>(k, 0.0));
  for (std::size_t r = 0; r < k; ++r)
    for (std::size_t c = 0; c < k; ++c)
      for (std::size_t i = 0; i < n; ++i) a[r][c] += x[r][i] * x[c][i];
  std::vector<std::vector<double>> out;
  for (const auto& y : ys) {
    std::vector<std::vector<double>> m = a;
    for (std::size_t r = 0; r < k; ++r) {
      double s = 0;
      for (std::size_t i = 0; i < n; ++i) s += x[r][i] * y[i];
      m[r].push_back(s);
    }
    for (std::size_t c = 0; c < k; ++c) {
      std::size_t piv = c;
      for (std::size_t r = c + 1; r < k; ++r)
        if (std::abs(m[r][c]) > std::abs(m[piv][c])) piv = r;
      std::swap(m[c], m[piv]);
      if (std::abs(m[c][c]) < 1e-12) throw std::invalid_argument("plot_weak_iv: collinear regressors");
      for (std::size_t r = 0; r < k; ++r)
        if (r != c) {
          const double f = m[r][c] / m[c][c];
          for (std::size_t j = c; j <= k; ++j) m[r][j] -= f * m[c][j];
        }
    }
    std::vector<double> res = y;
    for (std::size_t r = 0; r < k; ++r) {
      const double b = m[r][k] / m[r][r];
      for (std::size_t i = 0; i < n; ++i) res[i] -= b * x[r][i];
    }
    out.push_back(std::move(res));
  }
  return out;
}

/// @brief Copies a matrix into one vector per column.
std::vector<std::vector<double>> columns(const Matrix& m) {
  std::vector<std::vector<double>> c(m.cols(), std::vector<double>(m.rows()));
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) c[j][i] = m(i, j);
  return c;
}

} // namespace

RLayout plot_weak_iv(const std::vector<double>& outcome, const std::vector<double>& endogenous, const Matrix& instruments,
                     const Matrix& controls, const WeakIvOptions& options, const std::vector<double>& beta_grid) {
  const auto fit = weak_iv_inference(outcome, endogenous, instruments, controls, options);
  const std::size_t n = endogenous.size();
  // First stage after partialling out the controls (and intercept).
  auto x = columns(controls);
  if (options.intercept) x.emplace_back(n, 1.0);
  auto zc = residualize(columns(instruments), x);
  const auto dres = residualize({endogenous}, x)[0];
  // Fitted values of d on the partialled instruments.
  const auto resid_on_z = residualize({dres}, zc)[0];
  std::vector<double> fitted(n);
  for (std::size_t i = 0; i < n; ++i) fitted[i] = dres[i] - resid_on_z[i];
  auto first = RPlot::create();
  first.points(fitted, dres, RGBA{100, 116, 139, 0.55}, 3.5);
  {
    const auto [lo_it, hi_it] = std::ranges::minmax_element(dres);
    first.lines({*lo_it, *hi_it}, {*lo_it, *hi_it}, kBlue, 1.8);
    first.x_limits(*lo_it, *hi_it).y_limits(*lo_it, *hi_it);
  }
  first.title("First stage")
      .subtitle(std::format("F = {:.3g} on {} and {} df", fit.first_stage_f, fit.df1, fit.df2))
      .x_label("Fit from the instruments")
      .y_label("Endogenous regressor (controls partialled out)");

  std::vector<double> grid = beta_grid;
  if (grid.empty()) {
    const double half = std::max(8 * fit.tsls.standard_error, 1.0);
    grid = linspace(fit.tsls.estimate - half, fit.tsls.estimate + half, 201);
  }
  if (grid.size() < 2) throw std::invalid_argument("plot_weak_iv: need at least two grid points");
  std::ranges::sort(grid);
  std::vector<double> pv;
  for (double b : grid) {
    auto o = options;
    o.null_value = b;
    pv.push_back(weak_iv_inference(outcome, endogenous, instruments, controls, o).ar_p_value);
  }
  const double g0 = grid.front(), g1 = grid.back();
  auto ar = RPlot::create();
  ar.lines(grid, pv, "Anderson–Rubin p-value", kBlue, 2.2).abline_h(options.alpha, kGrey, 1.0);
  // AR set pieces clipped to the grid, at y = 1.1; 2SLS interval at y = 1.2.
  std::vector<double> sx0, sx1, sy;
  for (const auto& [lo, hi] : fit.ar_set.pieces) {
    const double a = std::max(lo, g0), b = std::min(hi, g1);
    if (a <= b) sx0.push_back(a), sx1.push_back(b), sy.push_back(1.1);
  }
  if (!sx0.empty()) ar.segments(sx0, sy, sx1, sy, kBlue, 4.0);
  ar.segments({std::max(fit.tsls.lower, g0)}, {1.2}, {std::min(fit.tsls.upper, g1)}, {1.2}, kRed, 4.0)
      .points({fit.tsls.estimate}, {1.2}, kInk, 5);
  ar.text(0.5 * (g0 + g1), 1.36, "bars: AR set (blue), 2SLS Wald interval and estimate (red)", kInk, 12);
  std::string shape;
  switch (fit.ar_set.shape) {
    case ConfidenceSetShape::interval: shape = "bounded"; break;
    case ConfidenceSetShape::two_rays: shape = "two unbounded rays"; break;
    case ConfidenceSetShape::whole_line: shape = "the whole line"; break;
    case ConfidenceSetShape::empty: shape = "empty"; break;
  }
  ar.title("Anderson–Rubin confidence set")
      .subtitle(std::format("{:g}% AR set is {}; 2SLS {:.3g} [{:.3g}, {:.3g}]", 100 * (1 - options.alpha), shape,
                            fit.tsls.estimate, fit.tsls.lower, fit.tsls.upper))
      .x_label("Hypothesised coefficient β₀")
      .y_label("AR p-value")
      .x_limits(g0, g1)
      .y_limits(0, 1.44);
  auto layout = RLayout::create(1, 2);
  layout.add(first).add(ar).size(1200, 440).fit_panels();
  return layout;
}

} // namespace datamunge::causal
