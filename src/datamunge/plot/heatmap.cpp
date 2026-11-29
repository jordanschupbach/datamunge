/// @file heatmap.cpp
/// @brief Colour scales, annotated heatmaps, colour bars and filled contours.

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {
namespace {

/// @brief Linear interpolation between two colours, channel by channel (alpha included).
/// @param a Colour at t = 0.
/// @param b Colour at t = 1.
/// @param t Mixing fraction in [0, 1].
/// @return The mixed colour.
RGBA mix(RGBA a, RGBA b, double t) {
  auto ch = [t](int u, int v) { return static_cast<int>(std::lround(u + (v - u) * t)); };
  return RGBA{ch(a.r, b.r), ch(a.g, b.g), ch(a.b, b.b), a.alpha + (b.alpha - a.alpha) * t};
}

/// @brief Throws unless @p v is finite.
/// @param v Value to check.
/// @param what Message for the exception.
/// @throws std::invalid_argument If v is NaN or infinite.
void require_finite(double v, const char* what) {
  if (!std::isfinite(v)) throw std::invalid_argument(what);
}

/// @brief Approximate rendered width of @p text in pixels (0.6 em per character).
/// @param text Text to measure (UTF-8 continuation bytes are not counted).
/// @param font_size Font size in pixels.
/// @return Estimated width.
double text_width_px(const std::string& text, double font_size) {
  std::size_t chars = 0;
  for (unsigned char c : text) chars += (c & 0xC0) != 0x80;
  return 0.6 * font_size * static_cast<double>(chars);
}

/// @brief Plot-area width in pixels after the default or custom horizontal margins.
/// @param plot Plot whose canvas is measured.
/// @return Usable width (at least 100 pixels).
double plot_area_px(const Plot& plot) {
  const double margins = plot.has_custom_margins() ? plot.margin_left() + plot.margin_right() : 114.0;
  return std::max(100.0, static_cast<double>(plot.width()) - margins);
}

} // namespace

ColorScale ColorScale::sequential(double low, double high, std::vector<RGBA> palette) {
  require_finite(low, "ColorScale::sequential: low must be finite");
  require_finite(high, "ColorScale::sequential: high must be finite");
  ColorScale s;
  s.palette = palette.empty() ? viridis_colors(256) : std::move(palette);
  s.low     = low;
  s.high    = high;
  return s;
}

ColorScale ColorScale::diverging(double low, double high, double center, std::vector<RGBA> palette) {
  require_finite(low, "ColorScale::diverging: low must be finite");
  require_finite(high, "ColorScale::diverging: high must be finite");
  require_finite(center, "ColorScale::diverging: center must be finite");
  if (center < low || center > high) throw std::invalid_argument("ColorScale::diverging: center must lie in [low, high]");
  ColorScale s;
  s.palette = palette.empty() ? diverging_colors(255) : std::move(palette);
  s.low     = low;
  s.high    = high;
  s.center  = center;
  return s;
}

ColorScale ColorScale::fit(const std::vector<double>& values, std::vector<RGBA> palette) {
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (double v : values) {
    if (!std::isfinite(v)) continue;
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  if (!(lo <= hi)) lo = 0.0, hi = 1.0;
  return sequential(lo, hi, std::move(palette));
}

ColorScale ColorScale::fit_diverging(const std::vector<double>& values, double center, std::vector<RGBA> palette) {
  double m = 0.0;
  for (double v : values)
    if (std::isfinite(v)) m = std::max(m, std::abs(v - center));
  if (m == 0.0) m = 1.0;
  return diverging(center - m, center + m, center, std::move(palette));
}

bool ColorScale::is_diverging() const noexcept { return std::isfinite(center); }

double ColorScale::position(double value) const {
  if (std::isnan(value)) return value;
  double t = 0.5;
  if (is_diverging()) {
    if (value < center)
      t = center > low ? 0.5 * (value - low) / (center - low) : 0.0;
    else if (value > center)
      t = high > center ? 0.5 + 0.5 * (value - center) / (high - center) : 1.0;
  } else if (high > low) {
    t = (value - low) / (high - low);
  }
  return std::clamp(t, 0.0, 1.0);
}

RGBA ColorScale::operator()(double value) const {
  if (palette.empty()) throw std::invalid_argument("ColorScale: palette is empty");
  const double t = position(value);
  if (std::isnan(t)) return missing;
  if (palette.size() == 1) return palette[0];
  const double      u = t * static_cast<double>(palette.size() - 1);
  const std::size_t k = std::min(static_cast<std::size_t>(u), palette.size() - 2);
  return mix(palette[k], palette[k + 1], u - static_cast<double>(k));
}

double ColorScale::value_at(double t) const {
  t = std::clamp(t, 0.0, 1.0);
  if (is_diverging()) return t <= 0.5 ? low + (center - low) * (t / 0.5) : center + (high - center) * ((t - 0.5) / 0.5);
  return low + (high - low) * t;
}

RGBA contrasting_text(RGBA background) {
  auto lin = [](int c) {
    const double s = std::clamp(c, 0, 255) / 255.0;
    return s <= 0.03928 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
  };
  const double lum = 0.2126 * lin(background.r) + 0.7152 * lin(background.g) + 0.0722 * lin(background.b);
  // Contrast with white is 1.05 / (lum + 0.05); with near-black about (lum + 0.05) / 0.06.
  return (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.0595) ? RGBA{255, 255, 255} : RGBA{17, 24, 39};
}

std::vector<double> pretty_ticks(double low, double high, std::size_t target) {
  if (!(std::isfinite(low) && std::isfinite(high))) return {};
  if (high < low) std::swap(low, high);
  if (high == low) return {low};
  target            = std::max<std::size_t>(target, 1);
  const double raw  = (high - low) / static_cast<double>(target);
  const double mag  = std::pow(10.0, std::floor(std::log10(raw)));
  double       step = mag;
  for (double m : {1.0, 2.0, 2.5, 5.0, 10.0}) {
    step = m * mag;
    if (step >= raw * 0.999) break;
  }
  std::vector<double> ticks;
  const double        eps = step * 1e-9;
  for (double t = std::ceil((low - eps) / step) * step; t <= high + eps; t += step) {
    ticks.push_back(std::abs(t) < eps ? 0.0 : t);
  }
  return ticks;
}

std::string format_value(double value, int digits) {
  if (std::isnan(value)) return "NA";
  digits    = std::clamp(digits, 0, 12);
  auto text = std::format("{:.{}f}", value, digits);
  if (text.find('.') != std::string::npos) {
    while (text.back() == '0') text.pop_back();
    if (text.back() == '.') text.pop_back();
  }
  if (text == "-0") text = "0";
  return text;
}

std::array<double, 4> data_bounds(const Plot& plot) {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  double           x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
  for (const auto& s : plot.series()) {
    for (double v : s.x)
      if (std::isfinite(v)) x0 = std::min(x0, v), x1 = std::max(x1, v);
    for (double v : s.y)
      if (std::isfinite(v)) y0 = std::min(y0, v), y1 = std::max(y1, v);
  }
  if (plot.has_x_limits()) x0 = plot.x_min(), x1 = plot.x_max();
  if (plot.has_y_limits()) y0 = plot.y_min(), y1 = plot.y_max();
  if (!(x0 <= x1)) x0 = x1 = nan;
  if (!(y0 <= y1)) y0 = y1 = nan;
  return {x0, x1, y0, y1};
}

RPlot& add_color_bar(RPlot& plot, const ColorScale& scale, const ColorBarOptions& options) {
  if (options.steps == 0) throw std::invalid_argument("add_color_bar: steps must be positive");
  const auto b = data_bounds(plot);
  if (std::isnan(b[0]) || std::isnan(b[2])) throw std::invalid_argument("add_color_bar: plot has no data or limits");
  const double span  = b[1] > b[0] ? b[1] - b[0] : 1.0;
  const double y_lo  = b[2], y_hi = b[3] > b[2] ? b[3] : b[2] + 1.0;
  const auto   ticks = options.ticks.empty() ? pretty_ticks(scale.low, scale.high, 5) : options.ticks;

  double label_px = 0.0;
  for (double t : ticks) label_px = std::max(label_px, text_width_px(format_value(t, options.digits), options.font_size));
  label_px += 22.0;
  label_px = std::max(label_px, text_width_px(options.label, options.font_size) * 0.5 + 4.0);
  const double base   = span * (1.0 + options.gap_fraction + options.width_fraction);
  const double avail  = plot_area_px(plot);
  const double total  = base / std::max(0.2, 1.0 - label_px / avail);
  const double left   = b[0] + span * (1.0 + options.gap_fraction);
  const double right  = left + span * options.width_fraction;
  const double unit   = total / avail;  // data units per pixel
  const double bar_lo = y_lo, bar_hi = y_hi - (options.label.empty() ? 0.0 : (y_hi - y_lo) * 0.08);

  const double dy = (bar_hi - bar_lo) / static_cast<double>(options.steps);
  for (std::size_t k = 0; k < options.steps; ++k) {
    const double t   = (static_cast<double>(k) + 0.5) / static_cast<double>(options.steps);
    const double bot = bar_lo + dy * static_cast<double>(k);
    const double top = std::min(bar_hi, bot + dy * 1.15);
    plot.polygon({left, right, right, left}, {bot, bot, top, top}, scale(scale.value_at(t)), true);
  }
  plot.polygon({left, right, right, left}, {bar_lo, bar_lo, bar_hi, bar_hi}, RGBA{55, 65, 81}, false);
  for (double t : ticks) {
    const double pos = scale.position(t);
    if (std::isnan(pos)) continue;
    const double y     = bar_lo + pos * (bar_hi - bar_lo);
    const auto   label = format_value(t, options.digits);
    plot.segments({right}, {y}, {right + 5 * unit}, {y}, RGBA{55, 65, 81}, 1.0);
    plot.text(right + (8.0 + text_width_px(label, options.font_size) / 2.0) * unit, y, label, RGBA{55, 65, 81},
              options.font_size);
  }
  if (!options.label.empty()) {
    plot.text((left + right) / 2.0 + text_width_px(options.label, options.font_size) * 0.25 * unit,
              y_hi - (y_hi - y_lo) * 0.03, options.label, RGBA{31, 41, 55}, options.font_size);
  }
  plot.x_limits(b[0], b[0] + total);
  plot.y_limits(y_lo, y_hi);
  plot.show_grid(false);
  return plot;
}

RPlot& add_heatmap(RPlot& plot, const std::vector<std::vector<double>>& values, const HeatmapOptions& options) {
  if (values.empty() || values[0].empty()) throw std::invalid_argument("add_heatmap: matrix is empty");
  const std::size_t rows = values.size(), cols = values[0].size();
  for (const auto& r : values)
    if (r.size() != cols) throw std::invalid_argument("add_heatmap: matrix rows differ in length");
  if (!options.row_labels.empty() && options.row_labels.size() != rows)
    throw std::invalid_argument("add_heatmap: need one row label per row");
  if (!options.col_labels.empty() && options.col_labels.size() != cols)
    throw std::invalid_argument("add_heatmap: need one column label per column");
  if (!options.cell_text.empty()) {
    if (options.cell_text.size() != rows) throw std::invalid_argument("add_heatmap: cell_text must match the matrix");
    for (const auto& r : options.cell_text)
      if (r.size() != cols) throw std::invalid_argument("add_heatmap: cell_text must match the matrix");
  }
  std::vector<double> flat;
  flat.reserve(rows * cols);
  for (const auto& r : values) flat.insert(flat.end(), r.begin(), r.end());
  const ColorScale scale = options.scale ? *options.scale
                           : options.diverging ? ColorScale::fit_diverging(flat, options.center)
                                               : ColorScale::fit(flat);
  const bool borders = options.cell_border.alpha > 0.0;
  for (std::size_t i = 0; i < rows; ++i) {
    const double yc = static_cast<double>(rows - 1 - i);
    for (std::size_t j = 0; j < cols; ++j) {
      const double xc = static_cast<double>(j);
      const double v  = values[i][j];
      const RGBA   c  = scale(v);
      plot.polygon({xc - 0.5, xc + 0.5, xc + 0.5, xc - 0.5}, {yc - 0.5, yc - 0.5, yc + 0.5, yc + 0.5}, c, true);
      const std::string text = !options.cell_text.empty() ? options.cell_text[i][j]
                               : options.show_values && !std::isnan(v) ? format_value(v, options.digits)
                                                                       : std::string{};
      if (!text.empty()) plot.text(xc, yc, text, contrasting_text(c), options.font_size);
    }
  }
  if (borders) {
    std::vector<double> x0, y0, x1, y1;
    for (std::size_t j = 1; j < cols; ++j) {
      const double x = static_cast<double>(j) - 0.5;
      x0.push_back(x), y0.push_back(-0.5), x1.push_back(x), y1.push_back(static_cast<double>(rows) - 0.5);
    }
    for (std::size_t i = 1; i < rows; ++i) {
      const double y = static_cast<double>(i) - 0.5;
      x0.push_back(-0.5), y0.push_back(y), x1.push_back(static_cast<double>(cols) - 0.5), y1.push_back(y);
    }
    if (!x0.empty()) plot.segments(x0, y0, x1, y1, options.cell_border, 1.0);
  }
  plot.show_grid(false);
  if (!options.col_labels.empty()) {
    std::vector<double> pos(cols);
    for (std::size_t j = 0; j < cols; ++j) pos[j] = static_cast<double>(j);
    plot.x_ticks(pos, options.col_labels);
  }
  if (!options.row_labels.empty()) {
    std::vector<double>      pos(rows);
    std::vector<std::string> labels(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      pos[i]    = static_cast<double>(i);
      labels[i] = options.row_labels[rows - 1 - i];
    }
    plot.y_ticks(pos, labels);
  }
  plot.x_limits(-0.5, static_cast<double>(cols) - 0.5);
  plot.y_limits(-0.5, static_cast<double>(rows) - 0.5);
  if (options.color_bar) add_color_bar(plot, scale, {.label = options.color_bar_label});
  return plot;
}

RPlot heatmap(const std::vector<std::vector<double>>& values, const HeatmapOptions& options) {
  auto plot = RPlot::create();
  plot.title("").x_label("").y_label("");
  add_heatmap(plot, values, options);
  return plot;
}

std::size_t contour_band(const std::vector<double>& levels, double value) {
  if (levels.size() < 2) throw std::invalid_argument("contour_band: need at least two levels");
  const auto it = std::upper_bound(levels.begin(), levels.end(), value);
  const auto k  = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, it - levels.begin() - 1));
  return std::min(k, levels.size() - 2);
}

RPlot& add_filled_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<std::vector<double>>& z, const FilledContourOptions& options) {
  if (x.size() < 2 || y.size() < 2 || z.size() != x.size())
    throw std::invalid_argument("add_filled_contours: need at least 2 x and y values and one row of z per x");
  for (const auto& r : z)
    if (r.size() != y.size()) throw std::invalid_argument("add_filled_contours: each row of z needs one value per y");
  for (std::size_t i = 1; i < x.size(); ++i)
    if (!(x[i] > x[i - 1])) throw std::invalid_argument("add_filled_contours: x must increase");
  for (std::size_t j = 1; j < y.size(); ++j)
    if (!(y[j] > y[j - 1])) throw std::invalid_argument("add_filled_contours: y must increase");
  std::vector<double> flat;
  for (const auto& r : z) flat.insert(flat.end(), r.begin(), r.end());
  const ColorScale fitted = ColorScale::fit(flat);
  auto             levels = options.levels.empty() ? pretty_ticks(fitted.low, fitted.high, 8) : options.levels;
  if (levels.size() < 2) levels = {fitted.low, fitted.high > fitted.low ? fitted.high : fitted.low + 1.0};
  for (std::size_t k = 1; k < levels.size(); ++k)
    if (!(levels[k] > levels[k - 1])) throw std::invalid_argument("add_filled_contours: levels must increase");
  const ColorScale scale = options.scale ? *options.scale : ColorScale::sequential(levels.front(), levels.back());
  std::vector<RGBA> fills(levels.size() - 1);
  for (std::size_t k = 0; k + 1 < levels.size(); ++k) fills[k] = scale(0.5 * (levels[k] + levels[k + 1]));

  // Bilinear value at a point inside the grid; NaN if any corner is NaN.
  auto value = [&](double px, double py) {
    const auto ix = std::min<std::size_t>(std::upper_bound(x.begin(), x.end(), px) - x.begin(), x.size() - 1);
    const auto iy = std::min<std::size_t>(std::upper_bound(y.begin(), y.end(), py) - y.begin(), y.size() - 1);
    const std::size_t i1 = std::max<std::size_t>(ix, 1), j1 = std::max<std::size_t>(iy, 1);
    const double tx = (px - x[i1 - 1]) / (x[i1] - x[i1 - 1]), ty = (py - y[j1 - 1]) / (y[j1] - y[j1 - 1]);
    return (1 - tx) * (1 - ty) * z[i1 - 1][j1 - 1] + tx * (1 - ty) * z[i1][j1 - 1] + (1 - tx) * ty * z[i1 - 1][j1] +
           tx * ty * z[i1][j1];
  };
  const std::size_t nx = (x.size() - 1) * 4, ny = (y.size() - 1) * 4;
  const double      x_lo = x.front(), x_hi = x.back(), y_lo = y.front(), y_hi = y.back();
  const double      dx = (x_hi - x_lo) / static_cast<double>(nx), dy = (y_hi - y_lo) / static_cast<double>(ny);
  for (std::size_t gy = 0; gy < ny; ++gy) {
    const double py = y_lo + (static_cast<double>(gy) + 0.5) * dy;
    std::size_t  run_start = 0, run_band = SIZE_MAX;
    for (std::size_t gx = 0; gx <= nx; ++gx) {
      std::size_t band = SIZE_MAX;
      if (gx < nx) {
        const double v = value(x_lo + (static_cast<double>(gx) + 0.5) * dx, py);
        if (!std::isnan(v)) band = contour_band(levels, v);
      }
      if (band == run_band) continue;
      if (run_band != SIZE_MAX) {
        const double left = x_lo + static_cast<double>(run_start) * dx;
        const double right = std::min(x_hi, x_lo + (static_cast<double>(gx) + 0.25) * dx);
        const double bottom = y_lo + static_cast<double>(gy) * dy, top = std::min(y_hi, bottom + 1.25 * dy);
        plot.polygon({left, right, right, left}, {bottom, bottom, top, top}, fills[run_band], true);
      }
      run_start = gx;
      run_band  = band;
    }
  }
  if (options.draw_lines && levels.size() > 2) {
    // RPlot::contour() takes rows of y holding x samples: transpose.
    std::vector<std::vector<double>> zt(y.size(), std::vector<double>(x.size()));
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t j = 0; j < y.size(); ++j) zt[j][i] = z[i][j];
    for (std::size_t k = 1; k + 1 < levels.size(); ++k) {
      plot.contour(x, y, zt, levels[k], options.line_color, options.line_width);
    }
  }
  plot.x_limits(x_lo, x_hi).y_limits(y_lo, y_hi);
  if (options.color_bar) {
    add_color_bar(plot, scale, {.label = options.color_bar_label, .ticks = levels});
  }
  return plot;
}

} // namespace datamunge::graphics
