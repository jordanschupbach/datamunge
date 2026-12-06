/// @file model_plot_helpers.hpp
/// @brief Internal helpers shared by the model-figure sources (not installed).
#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/linear_model_plots.h>

#include "../plot/detail/builder.hpp"
#include "detail/model_plot_helpers.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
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

/// @brief Calls @p f with C row views of @p m (on the stack for up to 16 rows).
template <class F>
inline decltype(auto) with_rows(const Rows& m, F&& f) {
  constexpr std::size_t kInline = 16;
  if (m.size() <= kInline) {
    datamunge_cvec_f64 v[kInline];
    for (std::size_t i = 0; i < m.size(); ++i) v[i] = datamunge_cvec_f64{m[i].data(), m[i].size(), 1};
    return f(static_cast<const datamunge_cvec_f64*>(v));
  }
  const auto v = graphics::detail::rows(m);
  return f(v.data());
}

/// @brief Rows of a row-major p x p array.
inline Rows square_rows(const std::vector<double>& flat, std::size_t p) {
  Rows m;
  m.reserve(p);
  for (std::size_t i = 0; i < p; ++i) m.emplace_back(flat.begin() + i * p, flat.begin() + (i + 1) * p);
  return m;
}

/// @brief Least-squares fit by modified Gram–Schmidt QR.
/// @param x Design rows.
/// @param y Response.
/// @return {coefficients, residuals}; aliased columns get coefficient zero.
inline std::pair<std::vector<double>, std::vector<double>> least_squares(const Rows& x, const std::vector<double>& y) {
  const std::size_t n = x.size(), p = n ? x[0].size() : 0;
  std::vector<double> b(p), e(y.size());
  base::check(with_rows(x, [&](const datamunge_cvec_f64* rows) {
    return datamunge_stats_detail_least_squares(rows, n, y.data(), y.size(), b.data(), e.data());
  }));
  return {b, e};
}

/// @brief Inverse of a small symmetric positive-definite matrix by Gauss–Jordan elimination.
/// @param a Matrix.
/// @param who Caller for messages.
/// @return The inverse.
/// @throws std::invalid_argument If @p a is singular.
inline Rows inverse(Rows a, const char* who) {
  const std::size_t p = a.size();
  double small[64];
  std::vector<double> large(p * p <= 64 ? 0 : p * p);
  double* inv = p * p <= 64 ? small : large.data();
  // No callbacks: only a failure needs base::check() (skips its pending-exception lookup).
  const datamunge_status st = with_rows(a, [&](const datamunge_cvec_f64* rows) {
    return datamunge_stats_detail_inverse(rows, p, who, inv);
  });
  if (st != DATAMUNGE_OK) base::check(st);
  Rows m;
  m.reserve(p);
  for (std::size_t i = 0; i < p; ++i) m.emplace_back(inv + i * p, inv + (i + 1) * p);
  return m;
}

/// @brief \f$X^\top X\f$ of design rows.
/// @param x Rows.
/// @return The cross-product matrix.
inline Rows crossprod(const Rows& x) {
  const std::size_t p = x.empty() ? 0 : x[0].size();
  std::vector<double> m(p * p);
  base::check(with_rows(x, [&](const datamunge_cvec_f64* rows) {
    return datamunge_stats_detail_crossprod(rows, x.size(), m.data());
  }));
  return square_rows(m, p);
}

/// @brief Quadratic form \f$v^\top A v\f$.
inline double quad(const Rows& a, const std::vector<double>& v) {
  return with_rows(a, [&](const datamunge_cvec_f64* rows) {
    return datamunge_stats_detail_quad(rows, v.data(), v.size());
  });
}

/// @brief Mean of the finite values of a vector.
inline double finite_mean(const std::vector<double>& v) { return datamunge_stats_detail_finite_mean(v.data(), v.size()); }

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
  const graphics::detail::TextArray l(labels);
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_detail_fit_row_labels(b.c(), l.data(), l.size(), subtitle));
}

/// @brief Draws horizontal bars from zero.
/// @param plot Plot.
/// @param values Bar lengths, bottom to top.
/// @param colors Colour per bar.
inline void hbars(RPlot& plot, const std::vector<double>& values, const std::vector<RGBA>& colors) {
  graphics::detail::Builder b(plot);
  base::check(
      datamunge_stats_detail_hbars(b.c(), values.data(), values.size(), graphics::detail::c(colors), colors.size()));
}

/// @brief y ticks at 0..n-1 with the given labels.
inline void label_rows(RPlot& plot, const std::vector<std::string>& labels) {
  const graphics::detail::TextArray l(labels);
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_detail_label_rows(b.c(), l.data(), l.size()));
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
/// @tparam Group Group identifier type, either a size_t index or its string label.
/// @return The grid frame and the setting identifier of each row.
template <class Group = std::string>
inline std::pair<dstruct::DataFrame, std::vector<Group>> reference_grid(const dstruct::DataFrame& data,
    const DesignInfo& info, const std::vector<Setting>& settings) {
  const auto preds = predictor_columns(info);
  const auto width = preds.size();
  std::vector<datamunge_stats_ReferenceCell> fixed;
  if (width && settings.size() > fixed.max_size() / width)
    throw std::length_error("reference_grid: too many settings");
  fixed.resize(width * settings.size());
  std::vector<datamunge_stats_ReferenceColumn> defaults(width);
  std::vector<std::vector<datamunge_text>> levels(width);
  for (std::size_t j = 0; j < width; ++j) {
    const auto& col = preds[j];
    bool needs_default = false;
    for (std::size_t i = 0; i < settings.size(); ++i) {
      auto& cell = fixed[i * width + j];
      const auto value = settings[i].find(col);
      if (value == settings[i].end()) {
        needs_default = true;
      } else if (const auto* number = std::get_if<double>(&value->second)) {
        cell.kind = DATAMUNGE_STATS_REFERENCE_NUMBER;
        cell.number = *number;
      } else {
        cell.kind = DATAMUNGE_STATS_REFERENCE_LABEL;
        cell.label = base::text(std::get<std::string>(value->second));
      }
    }
    const auto factor = info.categorical_levels.find(col);
    if (factor != info.categorical_levels.end()) {
      for (const auto& label : factor->second) levels[j].push_back(base::text(label));
      defaults[j] = {0, levels[j].data(), levels[j].size(), true};
    } else if (needs_default) {
      defaults[j].mean = finite_mean(present_values(data, col));
    }
  }
  datamunge_stats_ReferenceGrid native{};
  const base::Handle<datamunge_stats_ReferenceGrid, datamunge_stats_ReferenceGrid_clear> guard(&native);
  base::check(datamunge_stats_reference_grid(defaults.data(), width, fixed.data(), settings.size(), &native));
  std::vector<Group> groups;
  if constexpr (std::is_same_v<Group, std::size_t>) {
    if (native.rows) groups.assign(native.settings, native.settings + native.rows);
  } else {
    static_assert(std::is_same_v<Group, std::string>);
    groups.reserve(native.rows);
    for (std::size_t i = 0; i < native.rows; ++i) groups.push_back(std::to_string(native.settings[i]));
  }
  dstruct::DataFrame grid;
  for (std::size_t j = 0; j < width; ++j) {
    const bool categorical = native.rows ? native.cells[j].kind == DATAMUNGE_STATS_REFERENCE_LABEL
                                        : defaults[j].categorical;
    if (categorical) {
      std::vector<std::string> values;
      values.reserve(native.rows);
      for (std::size_t i = 0; i < native.rows; ++i) {
        const auto& cell = native.cells[i * width + j];
        if (cell.kind != DATAMUNGE_STATS_REFERENCE_LABEL) throw std::bad_variant_access();
        values.emplace_back(cell.label.data, cell.label.size);
      }
      grid.add_column(preds[j], values);
    } else {
      std::vector<double> values;
      values.reserve(native.rows);
      for (std::size_t i = 0; i < native.rows; ++i) {
        const auto& cell = native.cells[i * width + j];
        if (cell.kind != DATAMUNGE_STATS_REFERENCE_NUMBER) throw std::bad_variant_access();
        values.push_back(cell.number);
      }
      grid.add_column(preds[j], values);
    }
  }
  return {std::move(grid), std::move(groups)};
}



/// @brief Evenly spaced values.
/// @brief Points of the ellipse {c + A u : |u| = r} for a 2×2 symmetric positive semidefinite
///        matrix with A A' = [[s11, s12], [s12, s22]]; a singular matrix gives a segment.
inline std::pair<std::vector<double>, std::vector<double>> ellipse_points(double cx, double cy, double s11, double s12,
                                                                          double s22, double r, int n = 120) {
  const std::size_t m = n >= 0 ? static_cast<std::size_t>(n) + 1 : 0;
  std::vector<double> x(m), y(m);
  datamunge_stats_detail_ellipse_points(cx, cy, s11, s12, s22, r, n, x.data(), y.data());
  return {x, y};
}

inline std::vector<double> linspace(double a, double b, std::size_t n) {
  std::vector<double> v(n);
  datamunge_stats_detail_linspace(a, b, n, v.data());
  return v;
}

/// @brief Columns for a grid of @p panels: up to three, and a 2×2 grid for four.
inline std::size_t grid_cols(std::size_t panels) { return datamunge_stats_detail_grid_cols(panels); }

/// @brief Horizontal offset that keeps a label beside, not on top of, its point.
inline double label_offset(const std::vector<double>& x) { return datamunge_stats_detail_label_offset(x.data(), x.size()); }

/// @brief Labels points whose |value| exceeds a cut-off.
/// Only the @p most most extreme such points are labelled.
inline void label_beyond(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y, double cut,
                  const std::vector<std::string>& labels, bool two_sided = true, std::size_t most = 5) {
  const graphics::detail::TextArray l(labels);
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_detail_label_beyond(b.c(), x.data(), x.size(), y.data(), y.size(), cut, l.data(),
                                                  l.size(), two_sided, most));
}

/// Pushes overlapping text positions apart vertically (labels about @p w wide and @p h high).
inline void spread_labels(const std::vector<double>& x, std::vector<double>& y, double w, double h) {
  base::check(datamunge_stats_detail_spread_labels(x.data(), x.size(), y.data(), y.size(), w, h));
}


/// @brief Distinct labels in sorted order.
inline std::vector<std::string> sorted_levels(const std::vector<std::string>& labels) {
  const graphics::detail::TextArray l(labels);
  std::vector<std::size_t> order(labels.size());
  std::size_t count = 0;
  base::check(datamunge_stats_detail_sorted_levels(l.data(), l.size(), order.data(), &count));
  std::vector<std::string> levels;
  levels.reserve(count);
  for (std::size_t k = 0; k < count; ++k) levels.push_back(labels[order[k]]);
  return levels;
}

} // namespace datamunge::stats::plot_detail
