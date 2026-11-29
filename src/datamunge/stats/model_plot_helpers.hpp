/// @file model_plot_helpers.hpp
/// @brief Internal helpers shared by the model-figure sources (not installed).
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/formula.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace datamunge::stats::plot_detail {


using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using Rows = std::vector<std::vector<double>>;

inline constexpr RGBA kBlue{37, 99, 235};
inline constexpr RGBA kPoint{37, 99, 235, 0.6};
inline constexpr RGBA kRed{220, 38, 38};
inline constexpr RGBA kGrey{107, 114, 128};
inline constexpr RGBA kLight{156, 163, 175, 0.8};
inline constexpr RGBA kInk{17, 24, 39};
inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// @brief Least-squares fit by modified Gram–Schmidt QR.
/// @param x Design rows.
/// @param y Response.
/// @return {coefficients, residuals}; aliased columns get coefficient zero.
inline std::pair<std::vector<double>, std::vector<double>> least_squares(const Rows& x, const std::vector<double>& y) {
  const std::size_t n = x.size(), p = n ? x[0].size() : 0;
  std::vector<std::vector<double>> q(p, std::vector<double>(n));
  std::vector<std::vector<double>> r(p, std::vector<double>(p, 0.0));
  std::vector<bool> ok(p, true);
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t i = 0; i < n; ++i) q[j][i] = x[i][j];
    double norm0 = 0;
    for (double v : q[j]) norm0 += v * v;
    for (std::size_t k = 0; k < j; ++k) {
      if (!ok[k]) continue;
      double d = 0;
      for (std::size_t i = 0; i < n; ++i) d += q[k][i] * q[j][i];
      r[k][j] = d;
      for (std::size_t i = 0; i < n; ++i) q[j][i] -= d * q[k][i];
    }
    double norm = 0;
    for (double v : q[j]) norm += v * v;
    if (norm <= 1e-20 * std::max(norm0, 1e-300)) {
      ok[j] = false;
      continue;
    }
    norm = std::sqrt(norm);
    r[j][j] = norm;
    for (double& v : q[j]) v /= norm;
  }
  std::vector<double> qty(p, 0.0), b(p, 0.0);
  for (std::size_t j = 0; j < p; ++j)
    if (ok[j])
      for (std::size_t i = 0; i < n; ++i) qty[j] += q[j][i] * y[i];
  for (std::size_t j = p; j-- > 0;) {
    if (!ok[j]) continue;
    double s = qty[j];
    for (std::size_t k = j + 1; k < p; ++k) s -= r[j][k] * b[k];
    b[j] = s / r[j][j];
  }
  std::vector<double> e(y);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) e[i] -= x[i][j] * b[j];
  return {b, e};
}

/// @brief Inverse of a small symmetric positive-definite matrix by Gauss–Jordan elimination.
/// @param a Matrix.
/// @param who Caller for messages.
/// @return The inverse.
/// @throws std::invalid_argument If @p a is singular.
inline Rows inverse(Rows a, const char* who) {
  const std::size_t p = a.size();
  Rows inv(p, std::vector<double>(p, 0.0));
  for (std::size_t i = 0; i < p; ++i) inv[i][i] = 1;
  for (std::size_t c = 0; c < p; ++c) {
    std::size_t piv = c;
    for (std::size_t r = c + 1; r < p; ++r)
      if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
    if (std::abs(a[piv][c]) < 1e-12) throw std::invalid_argument(std::string(who) + ": singular information matrix");
    std::swap(a[c], a[piv]), std::swap(inv[c], inv[piv]);
    const double d = a[c][c];
    for (std::size_t k = 0; k < p; ++k) a[c][k] /= d, inv[c][k] /= d;
    for (std::size_t r = 0; r < p; ++r) {
      if (r == c) continue;
      const double f = a[r][c];
      for (std::size_t k = 0; k < p; ++k) a[r][k] -= f * a[c][k], inv[r][k] -= f * inv[c][k];
    }
  }
  return inv;
}

/// @brief \f$X^\top X\f$ of design rows.
/// @param x Rows.
/// @return The cross-product matrix.
inline Rows crossprod(const Rows& x) {
  const std::size_t p = x.empty() ? 0 : x[0].size();
  Rows m(p, std::vector<double>(p, 0.0));
  for (const auto& r : x)
    for (std::size_t a = 0; a < p; ++a)
      for (std::size_t b = 0; b < p; ++b) m[a][b] += r[a] * r[b];
  return m;
}

/// @brief Quadratic form \f$v^\top A v\f$.
inline double quad(const Rows& a, const std::vector<double>& v) {
  double s = 0;
  for (std::size_t i = 0; i < v.size(); ++i)
    for (std::size_t j = 0; j < v.size(); ++j) s += v[i] * a[i][j] * v[j];
  return s;
}

/// @brief Mean of the finite values of a vector.
inline double finite_mean(const std::vector<double>& v) {
  double s = 0;
  std::size_t n = 0;
  for (double x : v)
    if (std::isfinite(x)) s += x, ++n;
  return n ? s / n : kNaN;
}

/// @brief The non-null, finite values of a numeric column.
inline std::vector<double> present_values(const dstruct::DataFrame& data, const std::string& column) {
  const auto v = data.get_column(column).values();
  std::vector<double> out;
  for (std::size_t i = 0; i < v.size(); ++i)
    if (!data.is_null(column, i) && std::isfinite(v[i])) out.push_back(v[i]);
  return out;
}

/// @brief Widens the left margin so row labels drawn with label_rows() are not clipped.
/// @param plot Plot, after its title and subtitle are set.
/// @param labels Row labels.
/// @param subtitle Whether the plot has a subtitle.
inline void fit_row_labels(RPlot& plot, const std::vector<std::string>& labels, bool subtitle) {
  std::size_t longest = 0;
  for (const auto& l : labels) {
    std::size_t chars = 0;
    for (unsigned char ch : l) chars += (ch & 0xC0) != 0x80;
    longest = std::max(longest, chars);
  }
  const double left = std::max(90.0, 6.5 * static_cast<double>(longest) + 40.0);
  if (left > 90.0) plot.margins(left, 24, subtitle ? 96 : 72, 84);
}

/// @brief Draws horizontal bars from zero.
/// @param plot Plot.
/// @param values Bar lengths, bottom to top.
/// @param colors Colour per bar.
inline void hbars(RPlot& plot, const std::vector<double>& values, const std::vector<RGBA>& colors) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double y = static_cast<double>(i), v = values[i];
    plot.polygon({0, v, v, 0}, {y - 0.35, y - 0.35, y + 0.35, y + 0.35}, colors[i % colors.size()], true);
  }
}

/// @brief y ticks at 0..n-1 with the given labels.
inline void label_rows(RPlot& plot, const std::vector<std::string>& labels) {
  std::vector<double> at(labels.size());
  std::iota(at.begin(), at.end(), 0.0);
  plot.y_ticks(at, labels);
  plot.y_limits(-0.7, static_cast<double>(labels.size()) - 0.3);
}

/// @brief Adds the source columns that a resolved design column reads.
inline void collect_sources(const ResolvedColumn& c, std::vector<std::string>& out) {
  const auto add = [&](const std::string& s) {
    if (!s.empty() && std::ranges::find(out, s) == out.end()) out.push_back(s);
  };
  switch (c.kind) {
    case ResolvedColumnKind::Interaction:
      for (const auto& part : c.interaction_parts) collect_sources(part, out);
      break;
    case ResolvedColumnKind::BSpline:
      for (const auto& s : c.bspline_columns) add(s);
      break;
    default:
      add(c.source_column);
  }
}

/// @brief The source predictor columns of a resolved design.
inline std::vector<std::string> predictor_columns(const DesignInfo& info) {
  std::vector<std::string> out;
  for (const auto& c : info.columns) collect_sources(c, out);
  return out;
}

using Cell = std::variant<double, std::string>;
using Setting = std::map<std::string, Cell>;

/// @brief Builds a reference grid, one group per setting.
///
/// Each setting fixes some predictors; other numeric predictors are held at their means and
/// every level of the other factors is crossed with equal weight.
/// @return The grid frame and the group label of each row (the setting index).
inline std::pair<dstruct::DataFrame, std::vector<std::string>> reference_grid(const dstruct::DataFrame& data,
                                                                       const DesignInfo& info,
                                                                       const std::vector<Setting>& settings) {
  const auto preds = predictor_columns(info);
  std::vector<Setting> rows;
  std::vector<std::string> groups;
  for (std::size_t s = 0; s < settings.size(); ++s) {
    std::vector<Setting> expanded{settings[s]};
    for (const auto& col : preds) {
      if (settings[s].contains(col)) continue;
      if (const auto it = info.categorical_levels.find(col); it != info.categorical_levels.end()) {
        std::vector<Setting> next;
        for (const auto& e : expanded)
          for (const auto& lv : it->second) {
            auto copy = e;
            copy[col] = lv;
            next.push_back(std::move(copy));
          }
        expanded = std::move(next);
      } else {
        const double m = finite_mean(present_values(data, col));
        for (auto& e : expanded) e[col] = m;
      }
    }
    for (auto& e : expanded) rows.push_back(std::move(e)), groups.push_back(std::to_string(s));
  }
  dstruct::DataFrame grid;
  for (const auto& col : preds) {
    if (std::holds_alternative<std::string>(rows.front().at(col))) {
      std::vector<std::string> v;
      for (const auto& r : rows) v.push_back(std::get<std::string>(r.at(col)));
      grid.add_column(col, v);
    } else {
      std::vector<double> v;
      for (const auto& r : rows) v.push_back(std::get<double>(r.at(col)));
      grid.add_column(col, v);
    }
  }
  return {std::move(grid), std::move(groups)};
}



/// @brief Evenly spaced values.
/// @brief Points of the ellipse {c + A u : |u| = r} for a 2×2 symmetric positive semidefinite
///        matrix with A A' = [[s11, s12], [s12, s22]]; a singular matrix gives a segment.
inline std::pair<std::vector<double>, std::vector<double>> ellipse_points(double cx, double cy, double s11, double s12,
                                                                          double s22, double r, int n = 120) {
  const double tr = s11 + s22, det = s11 * s22 - s12 * s12;
  const double disc = std::sqrt(std::max(0.0, 0.25 * tr * tr - det));
  const double l1 = std::max(0.0, 0.5 * tr + disc), l2 = std::max(0.0, 0.5 * tr - disc);
  double vx = 1, vy = 0;
  if (std::abs(s12) > 1e-300) vx = l1 - s22, vy = s12;
  else if (s22 > s11) vx = 0, vy = 1;
  const double norm = std::hypot(vx, vy);
  vx /= norm, vy /= norm;
  std::vector<double> x, y;
  for (int k = 0; k <= n; ++k) {
    const double t = 2 * std::numbers::pi * k / n, a = r * std::sqrt(l1) * std::cos(t), b = r * std::sqrt(l2) * std::sin(t);
    x.push_back(cx + a * vx - b * vy);
    y.push_back(cy + a * vy + b * vx);
  }
  return {x, y};
}

inline std::vector<double> linspace(double a, double b, std::size_t n) {
  std::vector<double> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = n == 1 ? a : a + (b - a) * static_cast<double>(i) / (n - 1);
  return v;
}

/// @brief Columns for a grid of @p panels: up to three, and a 2×2 grid for four.
inline std::size_t grid_cols(std::size_t panels) { return panels <= 3 ? std::max<std::size_t>(panels, 1) : panels == 4 ? 2 : 3; }

/// @brief Horizontal offset that keeps a label beside, not on top of, its point.
inline double label_offset(const std::vector<double>& x) {
  if (x.empty()) return 0.0;
  const auto [lo, hi] = std::ranges::minmax(x);
  return 0.035 * std::max(hi - lo, 1e-12);
}

/// @brief Labels points whose |value| exceeds a cut-off.
/// Only the @p most most extreme such points are labelled.
inline void label_beyond(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y, double cut,
                  const std::vector<std::string>& labels, bool two_sided = true, std::size_t most = 5) {
  const double dx = label_offset(x);
  const auto size = [&](std::size_t i) { return two_sided ? std::abs(y[i]) : y[i]; };
  std::vector<std::size_t> idx;
  for (std::size_t i = 0; i < y.size(); ++i)
    if (size(i) > cut) idx.push_back(i);
  std::ranges::sort(idx, [&](auto a, auto b) { return size(a) > size(b); });
  if (idx.size() > most) idx.resize(most);
  for (auto i : idx) plot.text(x[i] + dx, y[i], labels[i], kInk, 10);
}

/// Pushes overlapping text positions apart vertically (labels about @p w wide and @p h high).
inline void spread_labels(const std::vector<double>& x, std::vector<double>& y, double w, double h) {
  for (int sweep = 0; sweep < 100; ++sweep) {
    bool moved = false;
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t j = i + 1; j < x.size(); ++j) {
        const double dy = y[j] - y[i];
        if (std::abs(x[j] - x[i]) >= w || std::abs(dy) >= h) continue;
        const double push = 0.5 * (h - std::abs(dy)) + 1e-9;
        const double dir = dy > 0 || (dy == 0 && j > i) ? 1.0 : -1.0;
        y[j] += dir * push, y[i] -= dir * push;
        moved = true;
      }
    if (!moved) break;
  }
}


/// @brief Distinct labels in sorted order.
inline std::vector<std::string> sorted_levels(const std::vector<std::string>& labels) {
  std::vector<std::string> levels(labels);
  std::ranges::sort(levels);
  levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
  return levels;
}

} // namespace datamunge::stats::plot_detail
