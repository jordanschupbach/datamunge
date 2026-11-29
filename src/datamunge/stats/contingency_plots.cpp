/// @file contingency_plots.cpp
/// @brief Mosaic, association and fourfold displays.

#include <datamunge/stats/contingency_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

struct Margins {
  std::vector<double> row, col;
  double n{};
};

Margins margins_of(const std::vector<double>& t, std::size_t r, std::size_t c, const char* who) {
  if (r == 0 || c == 0 || t.size() != r * c) throw std::invalid_argument(std::format("{}: table size must be nrows × ncols", who));
  Margins m{std::vector<double>(r, 0.0), std::vector<double>(c, 0.0), 0.0};
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j) {
      const double v = t[i * c + j];
      if (!(v >= 0) || !std::isfinite(v)) throw std::invalid_argument(std::format("{}: counts must be nonnegative", who));
      m.row[i] += v, m.col[j] += v, m.n += v;
    }
  if (!(m.n > 0)) throw std::invalid_argument(std::format("{}: empty table", who));
  return m;
}

std::vector<std::string> names_or(const std::vector<std::string>& names, std::size_t k, const char* prefix, const char* who) {
  if (names.empty()) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < k; ++i) out.push_back(std::format("{}{}", prefix, i + 1));
    return out;
  }
  if (names.size() != k) throw std::invalid_argument(std::format("{}: wrong number of category names", who));
  return names;
}

/// Friendly's residual shading.
RGBA shade(double r) {
  const double a = std::abs(r);
  if (a < 2) return RGBA{226, 232, 240};
  if (r > 0) return a >= 4 ? RGBA{37, 99, 235} : RGBA{147, 179, 245};
  return a >= 4 ? RGBA{220, 38, 38} : RGBA{241, 157, 157};
}

std::string chi_text(const std::vector<double>& res, std::size_t r, std::size_t c) {
  double x2 = 0;
  for (double v : res) x2 += v * v;
  const double df = static_cast<double>((r - 1) * (c - 1));
  const double p = df > 0 ? 1 - random::chi_squared_cdf(x2, df) : 1.0;
  return std::format("X² = {:.1f} on {:g} df, p {}; blue above, red below independence; |r| ≥ 2 pale, ≥ 4 strong", x2, df,
                     p < 1e-4 ? std::string("< 0.0001") : std::format("= {:.2g}", p));
}

void rect(RPlot& p, double x0, double y0, double x1, double y1, RGBA fill) {
  p.polygon({x0, x1, x1, x0}, {y0, y0, y1, y1}, fill, true);
}

} // namespace

std::vector<double> pearson_residuals(const std::vector<double>& table, std::size_t nrows, std::size_t ncols) {
  const auto m = margins_of(table, nrows, ncols, "pearson_residuals");
  std::vector<double> out(table.size(), 0.0);
  for (std::size_t i = 0; i < nrows; ++i)
    for (std::size_t j = 0; j < ncols; ++j) {
      const double e = m.row[i] * m.col[j] / m.n;
      if (e > 0) out[i * ncols + j] = (table[i * ncols + j] - e) / std::sqrt(e);
    }
  return out;
}

RPlot plot_mosaic(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                  const std::vector<std::string>& row_names, const std::vector<std::string>& col_names,
                  const std::string& row_label, const std::string& col_label) {
  const auto m = margins_of(table, nrows, ncols, "plot_mosaic");
  const auto rn = names_or(row_names, nrows, "R", "plot_mosaic");
  const auto cn = names_or(col_names, ncols, "C", "plot_mosaic");
  const auto res = pearson_residuals(table, nrows, ncols);
  const double gx = 0.015, gy = 0.015;
  const double wtot = 1 - gx * static_cast<double>(nrows - 1);
  auto p = RPlot::create();
  std::vector<double> xt, yt;
  std::vector<std::string> yl;
  double x = 0;
  for (std::size_t i = 0; i < nrows; ++i) {
    const double w = wtot * m.row[i] / m.n;
    double ncells = 0;
    for (std::size_t j = 0; j < ncols; ++j) ncells += m.col[j] > 0;
    const double htot = 1 - gy * (ncells - 1);
    double y = 1;
    for (std::size_t j = 0; j < ncols; ++j) {
      if (m.col[j] == 0) continue;
      const double h = m.row[i] > 0 ? htot * table[i * ncols + j] / m.row[i] : 0;
      if (w > 0 && h > 0) rect(p, x, y - h, x + w, y, shade(res[i * ncols + j]));
      if (i == 0) yt.push_back(y - h / 2), yl.push_back(cn[j]);
      y -= h + gy;
    }
    xt.push_back(x + w / 2);
    x += w + gx;
  }
  std::reverse(yt.begin(), yt.end()), std::reverse(yl.begin(), yl.end());
  p.x_ticks(xt, rn).y_ticks(yt, yl).show_grid(false);
  p.title("Mosaic plot")
      .subtitle(chi_text(res, nrows, ncols))
      .x_label(row_label)
      .y_label(col_label)
      .x_limits(-0.01, 1.01)
      .y_limits(-0.01, 1.01);
  return p;
}

RPlot plot_association(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                       const std::vector<std::string>& row_names, const std::vector<std::string>& col_names,
                       const std::string& row_label, const std::string& col_label) {
  const auto m = margins_of(table, nrows, ncols, "plot_association");
  const auto rn = names_or(row_names, nrows, "R", "plot_association");
  const auto cn = names_or(col_names, ncols, "C", "plot_association");
  const auto res = pearson_residuals(table, nrows, ncols);
  const auto e = [&](std::size_t i, std::size_t j) { return m.row[i] * m.col[j] / m.n; };
  // Column slots as wide as the widest bar in the column.
  std::vector<double> slot(ncols, 0.0), cx(ncols);
  double total = 0;
  for (std::size_t j = 0; j < ncols; ++j) {
    for (std::size_t i = 0; i < nrows; ++i) slot[j] = std::max(slot[j], std::sqrt(e(i, j)));
    total += slot[j];
  }
  const double gap = 0.15 * total / static_cast<double>(ncols);
  double x = 0;
  for (std::size_t j = 0; j < ncols; ++j) cx[j] = x + slot[j] / 2, x += slot[j] + gap;
  const double xmax = x - gap;
  // Row bands, stacked from the top.
  double rmax = 0;
  for (double r : res) rmax = std::max(rmax, std::abs(r));
  const double rgap = 0.15 * rmax;
  auto p = RPlot::create();
  std::vector<double> base(nrows);
  double y = 0;
  for (std::size_t i = 0; i < nrows; ++i) {
    double up = 0, down = 0;
    for (std::size_t j = 0; j < ncols; ++j) up = std::max(up, res[i * ncols + j]), down = std::min(down, res[i * ncols + j]);
    base[i] = y - up;
    for (std::size_t j = 0; j < ncols; ++j) {
      const double r = res[i * ncols + j], w = std::sqrt(e(i, j));
      if (r != 0 && w > 0) rect(p, cx[j] - w / 2, base[i] + std::min(0.0, r), cx[j] + w / 2, base[i] + std::max(0.0, r), shade(r));
    }
    p.segments({-0.02 * xmax}, {base[i]}, {1.02 * xmax}, {base[i]}, kInk, 1.0);
    y = base[i] + down - rgap;
  }
  std::vector<double> yt(base.rbegin(), base.rend());
  std::vector<std::string> yl(rn.rbegin(), rn.rend());
  p.x_ticks(cx, cn).y_ticks(yt, yl).show_grid(false);
  p.title("Association plot")
      .subtitle("bar height: Pearson residual; width ∝ √expected; area ∝ observed − expected")
      .x_label(col_label)
      .y_label(row_label)
      .x_limits(-0.04 * xmax, 1.04 * xmax)
      .y_limits(y + 0.5 * rgap, 0.5 * rgap);
  return p;
}

RLayout plot_fourfold(const std::vector<std::array<double, 4>>& tables, const std::vector<std::string>& strata,
                      const std::vector<std::string>& row_names, const std::vector<std::string>& col_names, double confidence,
                      std::size_t columns) {
  if (tables.empty()) throw std::invalid_argument("plot_fourfold: no tables");
  if (row_names.size() != 2 || col_names.size() != 2) throw std::invalid_argument("plot_fourfold: need two row and two column names");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_fourfold: confidence must lie in (0, 1)");
  if (columns == 0) throw std::invalid_argument("plot_fourfold: zero columns");
  const auto sn = names_or(strata, tables.size(), "Stratum ", "plot_fourfold");
  const double z = random::normal_quantile(0.5 + confidence / 2);
  const std::size_t k = tables.size(), cols = std::min(columns, k), rows = (k + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  // Quadrant k: angles and the corner for its count; cells 11 (top left), 12 (top right),
  // 21 (bottom left), 22 (bottom right).
  const double a0[4] = {std::numbers::pi / 2, 0, std::numbers::pi, 1.5 * std::numbers::pi};
  const double sx[4] = {-1, 1, -1, 1}, sy[4] = {1, 1, -1, -1};
  const auto arc = [&](int q, double radius, std::vector<double>& xs, std::vector<double>& ys) {
    for (int s = 0; s <= 40; ++s) {
      const double a = a0[q] + std::numbers::pi / 2 * s / 40.0;
      xs.push_back(radius * std::cos(a)), ys.push_back(radius * std::sin(a));
    }
  };
  // Radius for a standardized cell proportion: radius 1 at 1/4 (independence).
  const auto radius = [](double prop) { return 2 * std::sqrt(prop); };
  const auto cells = [](double psi) {
    const double s = std::sqrt(psi);
    return std::array<double, 4>{s / (2 * (1 + s)), 1 / (2 * (1 + s)), 1 / (2 * (1 + s)), s / (2 * (1 + s))};
  };
  for (std::size_t t = 0; t < k; ++t) {
    auto n = tables[t];
    for (double v : n)
      if (!(v >= 0) || !std::isfinite(v)) throw std::invalid_argument("plot_fourfold: counts must be nonnegative");
    if (n[0] + n[1] == 0 || n[2] + n[3] == 0 || n[0] + n[2] == 0 || n[1] + n[3] == 0)
      throw std::invalid_argument("plot_fourfold: a row or column is empty");
    auto a = n;
    if (std::ranges::any_of(a, [](double v) { return v == 0; }))
      for (auto& v : a) v += 0.5;
    const double lor = std::log(a[0] * a[3] / (a[1] * a[2]));
    const double se = std::sqrt(1 / a[0] + 1 / a[1] + 1 / a[2] + 1 / a[3]);
    const double lo = std::exp(lor - z * se), hi = std::exp(lor + z * se);
    const bool sig = lo > 1 || hi < 1;
    const auto c = cells(std::exp(lor));
    auto p = RPlot::create();
    for (int q = 0; q < 4; ++q) {
      const bool diag = q == 0 || q == 3;
      RGBA fill = diag ? kBlue : kRed;
      fill.alpha = sig ? 0.85 : 0.35;
      std::vector<double> xs{0}, ys{0};
      arc(q, radius(c[q]), xs, ys);
      p.polygon(xs, ys, fill, true);
      for (double psi : {lo, hi}) {
        std::vector<double> rx, ry;
        arc(q, radius(cells(psi)[q]), rx, ry);
        p.lines(rx, ry, RGBA{17, 24, 39, 0.75}, 1.0);
      }
      p.text(sx[q] * 1.25, sy[q] * 1.38, std::format("{:g}", n[q]), kInk, 12);
    }
    p.segments({-1.5, 0}, {0, -1.5}, {1.5, 0}, {0, 1.5}, kGrey, 0.8);
    p.text(0, 1.62, col_names[0] + "  |  " + col_names[1], kInk, 11);
    p.text(-1.62, 0.55, row_names[0], kInk, 11).text(-1.62, -0.55, row_names[1], kInk, 11);
    p.title(sn[t])
        .subtitle(std::format("odds ratio {:.2f} [{:.2f}, {:.2f}]", std::exp(lor), lo, hi))
        .x_label("")
        .y_label("")
        .x_limits(-2.0, 2.0)
        .y_limits(-1.6, 1.8)
        .aspect(1.0)
        .hide_axes()
        .show_grid(false);
    layout.add(p);
  }
  return layout;
}

} // namespace datamunge::stats
