/// @file heatmap.cpp
/// @brief Colour scales, annotated heatmaps, colour bars and filled contours: thin wrappers over
///        the C API (heatmap.h), writing into the RPlot through detail::Builder.

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/heatmap.h>
#include <datamunge/base/alloc.h>

#include "detail/builder.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {
namespace {

/// @brief Borrowed C view of a C++ colour scale (valid while @p s lives).
datamunge_plot_ColorScale view_of(const ColorScale& s) noexcept {
  datamunge_plot_ColorScale v;
  v.palette = detail::c(s.palette);
  v.n_palette = s.palette.size();
  v.low = s.low;
  v.high = s.high;
  v.center = s.center;
  v.missing = detail::c(s.missing);
  return v;
}

/// @brief Row views of a ragged string matrix flattened row-major, with each row's size.
struct TextMatrix {
  std::vector<datamunge_text> cells; ///< Every cell, row by row.
  std::vector<std::size_t> sizes;    ///< Cells per row.
  explicit TextMatrix(const std::vector<std::vector<std::string>>& m) {
    std::size_t total = 0;
    for (const auto& r : m) total += r.size();
    cells.reserve(total);
    sizes.reserve(m.size());
    for (const auto& r : m) {
      sizes.push_back(r.size());
      for (const auto& s : r) cells.push_back(base::text(s));
    }
  }
};

} // namespace

ColorScale ColorScale::sequential(double low, double high, std::vector<RGBA> palette) {
  datamunge_plot_ColorScale v;
  base::check(datamunge_plot_ColorScale_sequential(low, high, nullptr, 0, &v));
  ColorScale s;
  s.palette = palette.empty() ? viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE) : std::move(palette);
  s.low     = v.low;
  s.high    = v.high;
  return s;
}

ColorScale ColorScale::diverging(double low, double high, double center, std::vector<RGBA> palette) {
  datamunge_plot_ColorScale v;
  base::check(datamunge_plot_ColorScale_diverging(low, high, center, nullptr, 0, &v));
  ColorScale s;
  s.palette = palette.empty() ? diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE) : std::move(palette);
  s.low     = v.low;
  s.high    = v.high;
  s.center  = v.center;
  return s;
}

ColorScale ColorScale::fit(const std::vector<double>& values, std::vector<RGBA> palette) {
  double lo = 0.0, hi = 1.0;
  datamunge_plot_ColorScale_fit_range(values.data(), values.size(), &lo, &hi);
  return sequential(lo, hi, std::move(palette));
}

ColorScale ColorScale::fit_diverging(const std::vector<double>& values, double center, std::vector<RGBA> palette) {
  const double m = datamunge_plot_ColorScale_fit_diverging_half_width(values.data(), values.size(), center);
  return diverging(center - m, center + m, center, std::move(palette));
}

bool ColorScale::is_diverging() const noexcept {
  const auto v = view_of(*this);
  return datamunge_plot_ColorScale_is_diverging(&v);
}

double ColorScale::position(double value) const {
  const auto v = view_of(*this);
  return datamunge_plot_ColorScale_position(&v, value);
}

RGBA ColorScale::operator()(double value) const {
  const auto v = view_of(*this);
  datamunge_plot_RGB out{};
  // No callback runs here, so only a failed status needs base::check().
  if (const datamunge_status st = datamunge_plot_ColorScale_color(&v, value, &out); st != DATAMUNGE_OK) base::check(st);
  return detail::cpp(out);
}

double ColorScale::value_at(double t) const {
  const auto v = view_of(*this);
  return datamunge_plot_ColorScale_value_at(&v, t);
}

RGBA contrasting_text(RGBA background) { return detail::cpp(datamunge_plot_contrasting_text(detail::c(background))); }

std::vector<double> pretty_ticks(double low, double high, std::size_t target) {
  double* ticks = nullptr;
  std::size_t n = 0;
  base::check(datamunge_plot_pretty_ticks(low, high, target, &ticks, &n));
  std::vector<double> out;
  try {
    out.assign(ticks, ticks + n);
  } catch (...) {
    datamunge_free(ticks);
    throw;
  }
  datamunge_free(ticks);
  return out;
}

std::string format_value(double value, int digits) {
  char buffer[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  const std::size_t n = datamunge_plot_format_value(value, digits, buffer, sizeof buffer);
  return std::string(buffer, n);
}

std::array<double, 4> data_bounds(const Plot& plot) {
  std::array<double, 4> out{};
  // The builder only reads here (series views and settings).
  detail::Builder b(const_cast<Plot&>(plot));
  datamunge_plot_data_bounds(b.c(), out.data());
  return out;
}

RPlot& add_color_bar(RPlot& plot, const ColorScale& scale, const ColorBarOptions& options) {
  const auto v = view_of(scale);
  datamunge_plot_ColorBarOptions o = datamunge_plot_ColorBarOptions_default();
  o.label = base::text(options.label);
  o.ticks = options.ticks.data();
  o.n_ticks = options.ticks.size();
  o.digits = options.digits;
  o.steps = options.steps;
  o.width_fraction = options.width_fraction;
  o.gap_fraction = options.gap_fraction;
  o.font_size = options.font_size;
  detail::Builder b(plot);
  base::check(datamunge_plot_add_color_bar(b.c(), &v, &o));
  return plot;
}

namespace {
/// @brief The C options of @p options; its arrays borrow from @p options, @p rows and @p cells.
datamunge_plot_HeatmapOptions heatmap_options(const HeatmapOptions& options, const detail::TextArray& row_labels,
                                              const detail::TextArray& col_labels, const TextMatrix& cells) {
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  o.row_labels = row_labels.data();
  o.n_row_labels = row_labels.size();
  o.col_labels = col_labels.data();
  o.n_col_labels = col_labels.size();
  o.has_scale = options.scale.has_value();
  if (options.scale) o.scale = view_of(*options.scale);
  o.diverging = options.diverging;
  o.center = options.center;
  o.show_values = options.show_values;
  o.digits = options.digits;
  o.cell_text = cells.cells.data();
  o.cell_text_row_sizes = cells.sizes.data();
  o.cell_text_rows = cells.sizes.size();
  o.font_size = options.font_size;
  o.color_bar = options.color_bar;
  o.color_bar_label = base::text(options.color_bar_label);
  o.cell_border = detail::c(options.cell_border);
  return o;
}
} // namespace

RPlot& add_heatmap(RPlot& plot, const std::vector<std::vector<double>>& values, const HeatmapOptions& options) {
  const auto rows = detail::rows(values);
  const detail::TextArray row_labels(options.row_labels), col_labels(options.col_labels);
  const TextMatrix cells(options.cell_text);
  const auto o = heatmap_options(options, row_labels, col_labels, cells);
  detail::Builder b(plot);
  base::check(datamunge_plot_add_heatmap(b.c(), rows.data(), rows.size(), &o));
  return plot;
}

RPlot heatmap(const std::vector<std::vector<double>>& values, const HeatmapOptions& options) {
  const auto rows = detail::rows(values);
  const detail::TextArray row_labels(options.row_labels), col_labels(options.col_labels);
  const TextMatrix cells(options.cell_text);
  const auto o = heatmap_options(options, row_labels, col_labels, cells);
  auto plot = RPlot::create();
  detail::Builder b(plot);
  base::check(datamunge_plot_heatmap(b.c(), rows.data(), rows.size(), &o));
  return plot;
}

std::size_t contour_band(const std::vector<double>& levels, double value) {
  std::size_t k = 0;
  base::check(datamunge_plot_contour_band(levels.data(), levels.size(), value, &k));
  return k;
}

RPlot& add_filled_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<std::vector<double>>& z, const FilledContourOptions& options) {
  const auto rows = detail::rows(z);
  datamunge_plot_FilledContourOptions o = datamunge_plot_FilledContourOptions_default();
  o.levels = options.levels.data();
  o.n_levels = options.levels.size();
  o.has_scale = options.scale.has_value();
  if (options.scale) o.scale = view_of(*options.scale);
  o.draw_lines = options.draw_lines;
  o.line_color = detail::c(options.line_color);
  o.line_width = options.line_width;
  o.color_bar = options.color_bar;
  o.color_bar_label = base::text(options.color_bar_label);
  detail::Builder b(plot);
  base::check(datamunge_plot_add_filled_contours(b.c(), x.data(), x.size(), y.data(), y.size(), rows.data(),
                                                 rows.size(), &o));
  return plot;
}

} // namespace datamunge::graphics
