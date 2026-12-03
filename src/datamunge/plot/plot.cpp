/// @file plot.cpp
/// @brief graphics::Plot setters and graphics::RPlot verbs: thin wrappers over the C scene API
///        (plot.h), writing into the Plot's own vectors through detail::Builder; and RLayout's
///        building (its rendering is in render.cpp).

#include <datamunge/plot/plot.hpp>

#include "detail/builder.hpp"

#include <datamunge/dstruct/dataframe.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {

RGB::RGB(const std::string& text) {
  datamunge_plot_RGB c{};
  base::check(datamunge_plot_RGB_parse(base::text(text), &c));
  *this = detail::cpp(c);
}

RGB::RGB(const char* color) : RGB(std::string(color ? color : "")) {}

namespace detail {
/// @brief SVG body of @p plot as RLayout panels embed it (defined in render.cpp).
std::string plot_svg_body(const Plot& plot);
} // namespace detail

namespace {
using detail::c;
inline datamunge_text ctext(const std::string& s) noexcept { return base::text(s); }
} // namespace

Plot& Plot::size(std::size_t width, std::size_t height) {
  datamunge_plot_PlotSettings_set_size(&settings_, width, height);
  return *this;
}

Plot& Plot::title(std::string value) {
  title_ = std::move(value);
  return *this;
}

Plot& Plot::subtitle(std::string value) {
  subtitle_ = std::move(value);
  return *this;
}

Plot& Plot::x_label(std::string value) {
  x_label_ = std::move(value);
  return *this;
}

Plot& Plot::y_label(std::string value) {
  y_label_ = std::move(value);
  return *this;
}

Plot& Plot::background(RGB color) {
  settings_.background = detail::c(color);
  return *this;
}

Plot& Plot::axis_color(RGB color) {
  settings_.axis_color = detail::c(color);
  return *this;
}

Plot& Plot::grid_color(RGB color) {
  settings_.grid_color = detail::c(color);
  return *this;
}

Plot& Plot::show_grid(bool enabled) {
  settings_.show_grid = enabled;
  return *this;
}

Plot& Plot::aspect(double ratio) {
  base::check(datamunge_plot_PlotSettings_set_aspect(&settings_, ratio));
  return *this;
}

Plot& Plot::x_limits(double min_x, double max_x) {
  base::check(datamunge_plot_PlotSettings_set_x_limits(&settings_, min_x, max_x));
  return *this;
}

Plot& Plot::y_limits(double min_y, double max_y) {
  base::check(datamunge_plot_PlotSettings_set_y_limits(&settings_, min_y, max_y));
  return *this;
}

Plot& Plot::hide_axes(bool enabled) {
  settings_.hide_axes = enabled;
  return *this;
}

Plot& Plot::x_tick_labels(std::vector<std::string> labels) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_x_tick_labels(b.c(), l.data(), l.size()));
  return *this;
}

Plot& Plot::x_ticks(std::vector<double> positions, std::vector<std::string> labels) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_x_ticks(b.c(), positions.data(), positions.size(), l.data(), l.size()));
  return *this;
}

Plot& Plot::y_tick_labels(std::vector<std::string> labels) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_y_tick_labels(b.c(), l.data(), l.size()));
  return *this;
}

Plot& Plot::y_ticks(std::vector<double> positions, std::vector<std::string> labels) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_y_ticks(b.c(), positions.data(), positions.size(), l.data(), l.size()));
  return *this;
}

Plot& Plot::margins(double left, double right, double top, double bottom) {
  base::check(datamunge_plot_PlotSettings_set_margins(&settings_, left, right, top, bottom));
  return *this;
}

Plot& Plot::pretty_ticks(bool enabled) {
  settings_.pretty_ticks = enabled;
  return *this;
}

Plot& Plot::tick_font_size(double pixels) {
  base::check(datamunge_plot_PlotSettings_set_tick_font_size(&settings_, pixels));
  return *this;
}

DataSeries& Plot::add_series(DataSeries series) {
  series_.push_back(std::move(series));
  return series_.back();
}

Plot& Plot::add_reference_line(ABLine line) {
  ablines_.push_back(line);
  return *this;
}

Plot& Plot::add_legend_entry(LegendEntry entry) {
  legend_entries_.push_back(std::move(entry));
  return *this;
}

RPlot::RPlot(std::vector<double> x, std::vector<double> y)
    : RPlot((base::check(datamunge_plot_require_xy(x.size(), y.size(), "Plot(x, y)")),
             RPlot::plot(std::move(x), std::move(y)))) {}

RPlot RPlot::create() {
  return RPlot{};
}

RPlot& RPlot::size(std::size_t width, std::size_t height) {
  Plot::size(width, height);
  return *this;
}

RPlot& RPlot::title(std::string value) {
  Plot::title(std::move(value));
  return *this;
}

RPlot& RPlot::subtitle(std::string value) {
  Plot::subtitle(std::move(value));
  return *this;
}

RPlot& RPlot::x_label(std::string value) {
  Plot::x_label(std::move(value));
  return *this;
}

RPlot& RPlot::y_label(std::string value) {
  Plot::y_label(std::move(value));
  return *this;
}

RPlot& RPlot::background(RGB color) {
  Plot::background(color);
  return *this;
}

RPlot& RPlot::axis_color(RGB color) {
  Plot::axis_color(color);
  return *this;
}

RPlot& RPlot::grid_color(RGB color) {
  Plot::grid_color(color);
  return *this;
}

RPlot& RPlot::show_grid(bool enabled) {
  Plot::show_grid(enabled);
  return *this;
}

RPlot& RPlot::aspect(double ratio) {
  Plot::aspect(ratio);
  return *this;
}

RPlot& RPlot::x_limits(double min_x, double max_x) {
  Plot::x_limits(min_x, max_x);
  return *this;
}

RPlot& RPlot::y_limits(double min_y, double max_y) {
  Plot::y_limits(min_y, max_y);
  return *this;
}

RPlot& RPlot::hide_axes(bool enabled) {
  Plot::hide_axes(enabled);
  return *this;
}

RPlot& RPlot::x_tick_labels(std::vector<std::string> labels) {
  Plot::x_tick_labels(std::move(labels));
  return *this;
}

RPlot& RPlot::x_ticks(std::vector<double> positions, std::vector<std::string> labels) {
  Plot::x_ticks(std::move(positions), std::move(labels));
  return *this;
}

RPlot& RPlot::y_tick_labels(std::vector<std::string> labels) {
  Plot::y_tick_labels(std::move(labels));
  return *this;
}

RPlot& RPlot::y_ticks(std::vector<double> positions, std::vector<std::string> labels) {
  Plot::y_ticks(std::move(positions), std::move(labels));
  return *this;
}

RPlot& RPlot::margins(double left, double right, double top, double bottom) {
  Plot::margins(left, right, top, bottom);
  return *this;
}

RPlot& RPlot::tick_font_size(double pixels) {
  Plot::tick_font_size(pixels);
  return *this;
}

RPlot& RPlot::pretty_ticks(bool enabled) {
  Plot::pretty_ticks(enabled);
  return *this;
}

RPlot& RPlot::xlab(std::string value) { return x_label(std::move(value)); }

RPlot& RPlot::ylab(std::string value) { return y_label(std::move(value)); }

RPlot& RPlot::set_title(std::string value) { return title(std::move(value)); }

RPlot& RPlot::set_subtitle(std::string value) { return subtitle(std::move(value)); }

RPlot& RPlot::set_xlab(std::string value) { return xlab(std::move(value)); }

RPlot& RPlot::set_ylab(std::string value) { return ylab(std::move(value)); }

RPlot& RPlot::set_col(RGB color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_set_col(b.c(), c(color)));
  return *this;
}

RPlot& RPlot::set_col(std::string color) { return set_col(RGBA(color)); }

RPlot RPlot::plot(std::vector<double> x, std::vector<double> y, std::string type, std::string label, RGB color) {
  RPlot p;
  detail::Builder b(p);
  b.adopt(x).adopt(y).adopt(label);
  base::check(datamunge_plot_plot(b.c(), x.data(), x.size(), y.data(), y.size(), ctext(type), ctext(label), c(color)));
  return p;
}

RPlot RPlot::hist(std::vector<double> data, std::size_t bins, std::string label, RGB color) {
  RPlot p;
  detail::Builder b(p);
  base::check(datamunge_plot_hist(b.c(), data.data(), data.size(), bins, ctext(label), c(color)));
  return p;
}

RPlot RPlot::barplot(std::vector<double> heights, std::vector<std::string> names, std::string label, RGB color) {
  const detail::TextArray n(names);
  RPlot p;
  detail::Builder b(p);
  base::check(
      datamunge_plot_barplot(b.c(), heights.data(), heights.size(), n.data(), n.size(), ctext(label), c(color)));
  return p;
}

RPlot RPlot::boxplot(std::vector<std::vector<double>> groups, std::vector<std::string> names, RGB color) {
  const auto g = detail::rows(groups);
  const detail::TextArray n(names);
  RPlot p;
  detail::Builder b(p);
  base::check(datamunge_plot_boxplot(b.c(), g.data(), g.size(), n.data(), n.size(), c(color)));
  return p;
}

RPlot RPlot::boxplot(const dstruct::DataFrame& data, const std::string& value_column,
                     const std::string& group_column, RGB color) {
  std::vector<std::vector<double>> groups;
  std::vector<std::string>         names;
  for (auto& [name, values] : data.split(value_column, group_column)) {
    names.push_back(name);
    groups.push_back(std::move(values));
  }
  auto plt = boxplot(std::move(groups), std::move(names), color);
  plt.xlab(group_column).ylab(value_column);
  return plt;
}

RPlot RPlot::boxplot(std::vector<std::vector<double>> groups, std::vector<std::string> names, std::vector<RGB> colors) {
  const auto g = detail::rows(groups);
  const detail::TextArray n(names);
  RPlot p;
  detail::Builder b(p);
  base::check(datamunge_plot_boxplot_colors(b.c(), g.data(), g.size(), n.data(), n.size(), c(colors), colors.size()));
  return p;
}

RPlot RPlot::pie(std::vector<double> values, std::vector<std::string> names, std::vector<RGB> colors) {
  const detail::TextArray n(names);
  RPlot p;
  detail::Builder b(p);
  base::check(datamunge_plot_pie(b.c(), values.data(), values.size(), n.data(), n.size(), c(colors), colors.size()));
  return p;
}

RPlot RPlot::qqnorm(std::vector<double> data, std::string label, RGB color) {
  RPlot p;
  detail::Builder b(p);
  base::check(datamunge_plot_qqnorm(b.c(), data.data(), data.size(), ctext(label), c(color)));
  return p;
}

RPlot& RPlot::points(std::vector<double> x, std::vector<double> y, std::string label, RGB color, double marker_size) {
  detail::Builder b(*this);
  b.adopt(x).adopt(y).adopt(label);
  base::check(datamunge_plot_points(b.c(), x.data(), x.size(), y.data(), y.size(), ctext(label), c(color), marker_size));
  return *this;
}

RPlot& RPlot::marker(MarkerShape shape) {
  detail::Builder b(*this);
  base::check(datamunge_plot_marker(b.c(), static_cast<datamunge_plot_MarkerShape>(shape)));
  return *this;
}

RPlot& RPlot::points_colored(std::vector<double> x, std::vector<double> y,
                             std::vector<RGB> colors, double marker_size) {
  detail::Builder b(*this);
  b.adopt(x).adopt(y).adopt(colors);
  base::check(datamunge_plot_points_colored(b.c(), x.data(), x.size(), y.data(), y.size(), c(colors), colors.size(),
                                            marker_size));
  return *this;
}

RPlot& RPlot::line(std::vector<double> x, std::vector<double> y, std::string label, RGB color, double stroke_width) {
  detail::Builder b(*this);
  b.adopt(x).adopt(y).adopt(label);
  base::check(datamunge_plot_line(b.c(), x.data(), x.size(), y.data(), y.size(), ctext(label), c(color), stroke_width));
  return *this;
}

RPlot& RPlot::lines(std::vector<double> x, std::vector<double> y, std::string label, RGB color, double stroke_width) {
  return line(std::move(x), std::move(y), std::move(label), color, stroke_width);
}

RPlot& RPlot::points(std::vector<double> x, std::vector<double> y, RGB color, double marker_size) {
  return points(std::move(x), std::move(y), "", color, marker_size);
}

RPlot& RPlot::lines(std::vector<double> x, std::vector<double> y, RGB color, double stroke_width) {
  return line(std::move(x), std::move(y), "", color, stroke_width);
}

RPlot& RPlot::bars(std::vector<double> x, std::vector<double> y, std::string label, RGB color, double bar_width) {
  detail::Builder b(*this);
  b.adopt(x).adopt(y).adopt(label);
  base::check(datamunge_plot_bars(b.c(), x.data(), x.size(), y.data(), y.size(), ctext(label), c(color), bar_width));
  return *this;
}

RPlot& RPlot::box(double position, double whisker_lo, double q1, double median, double q3, double whisker_hi,
                   std::vector<double> outliers, RGB color, double width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_box(b.c(), position, whisker_lo, q1, median, q3, whisker_hi, outliers.data(),
                                 outliers.size(), c(color), width));
  return *this;
}

RPlot& RPlot::abline(double intercept, double slope, RGB color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_abline(b.c(), intercept, slope, c(color), stroke_width));
  return *this;
}

RPlot& RPlot::abline_h(double y_value, RGB color, double stroke_width) {
  return abline(y_value, 0.0, color, stroke_width);
}

RPlot& RPlot::abline_v(double x_value, RGB color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_abline_v(b.c(), x_value, c(color), stroke_width));
  return *this;
}

RPlot& RPlot::qqline(std::vector<double> data, RGB color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_qqline(b.c(), data.data(), data.size(), c(color), stroke_width));
  return *this;
}

RPlot& RPlot::legend(std::vector<std::string> labels, std::vector<RGB> colors) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_legend(b.c(), l.data(), l.size(), c(colors), colors.size()));
  return *this;
}

RPlot& RPlot::text(double x, double y, std::string label, RGB color, double font_size, double hjust) {
  detail::Builder b(*this);
  base::check(datamunge_plot_text(b.c(), x, y, base::text(label), c(color), font_size, hjust));
  return *this;
}

RPlot& RPlot::polygon(std::vector<double> x, std::vector<double> y, RGB color, bool filled) {
  detail::Builder b(*this);
  b.adopt(x).adopt(y);
  base::check(datamunge_plot_polygon(b.c(), x.data(), x.size(), y.data(), y.size(), c(color), filled));
  return *this;
}

RPlot& RPlot::image(const std::vector<double>& x, const std::vector<double>& y,
                    const std::vector<std::vector<double>>& z, std::vector<RGB> palette, double z_min,
                    double z_max) {
  const auto zr = detail::rows(z);
  detail::Builder b(*this);
  base::check(datamunge_plot_image(b.c(), x.data(), x.size(), y.data(), y.size(), zr.data(), zr.size(), c(palette),
                                   palette.size(), z_min, z_max));
  return *this;
}

namespace {
std::vector<RGB> palette_of(std::size_t n, datamunge_status (*f)(std::size_t, datamunge_plot_RGB*)) {
  std::vector<RGB> out(n);
  base::check(f(n, reinterpret_cast<datamunge_plot_RGB*>(out.data())));
  return out;
}
} // namespace

std::vector<RGB> terrain_colors(std::size_t n) { return palette_of(n, &datamunge_plot_terrain_colors); }

std::vector<RGB> diverging_colors(std::size_t n) { return palette_of(n, &datamunge_plot_diverging_colors); }

std::vector<RGB> viridis_colors(std::size_t n) { return palette_of(n, &datamunge_plot_viridis_colors); }

std::vector<RGB> value_colors(const std::vector<double>& values, std::vector<RGB> palette, double z_min,
                              double z_max) {
  std::vector<RGB> out(values.size());
  base::check(datamunge_plot_value_colors(values.data(), values.size(), c(palette), palette.size(), z_min, z_max,
                                          reinterpret_cast<datamunge_plot_RGB*>(out.data())));
  return out;
}

RPlot& RPlot::segments(std::vector<double> x0, std::vector<double> y0, std::vector<double> x1, std::vector<double> y1, RGB color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_segments(b.c(), x0.data(), x0.size(), y0.data(), y0.size(), x1.data(), x1.size(),
                                      y1.data(), y1.size(), c(color), stroke_width));
  return *this;
}

RLayout RLayout::create(std::size_t rows, std::size_t cols) {
  if (rows == 0 || cols == 0) {
    throw std::invalid_argument("RLayout::create: rows and cols must be positive");
  }
  RLayout layout;
  layout.rows_ = rows;
  layout.cols_ = cols;
  return layout;
}

RLayout& RLayout::add(const Plot& panel) {
  if (panels_.size() >= rows_ * cols_) {
    throw std::invalid_argument("RLayout::add: layout is already full");
  }
  panels_.push_back(Panel{panel, detail::plot_svg_body(panel)});
  return *this;
}

RLayout& RLayout::size(std::size_t width, std::size_t height) {
  width_ = width;
  height_ = height;
  return *this;
}

RLayout& RLayout::title(std::string value) {
  title_ = std::move(value);
  return *this;
}

const Plot& RLayout::panel(std::size_t index) const {
  if (index >= panels_.size()) {
    throw std::out_of_range("RLayout::panel: index out of range");
  }
  return panels_[index].plot;
}

RLayout& RLayout::fit_panels() {
  const std::size_t band = title_.empty() ? 0 : title_band_px;
  const std::size_t cell_w = std::max<std::size_t>(1, width_ / cols_);
  const std::size_t cell_h = std::max<std::size_t>(1, (height_ > band ? height_ - band : 1) / rows_);
  // Below min_panel_px the margins would not fit, so draw on a larger canvas with the cell's
  // aspect ratio and let rendering scale it into the cell.
  const double shortest = static_cast<double>(std::min(cell_w, cell_h));
  const double scale = shortest < static_cast<double>(min_panel_px) ? min_panel_px / shortest : 1.0;
  const auto canvas_w = static_cast<std::size_t>(std::lround(static_cast<double>(cell_w) * scale));
  const auto canvas_h = static_cast<std::size_t>(std::lround(static_cast<double>(cell_h) * scale));
  for (auto& panel : panels_) {
    panel.plot.size(canvas_w, canvas_h);
    panel.svg_fragment = detail::plot_svg_body(panel.plot);
  }
  return *this;
}

} // namespace datamunge::graphics
