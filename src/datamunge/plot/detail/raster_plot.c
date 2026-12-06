/** @file raster_plot.c
 *  @brief Plot geometry and native RGB8 drawing order for an immutable plot scene.
 */
#include "raster_plot.h"

#include "raster_text.h"
#include "text.h"

#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>

/** @brief Returns the lesser of two values, keeping the first on ties. */
static inline double min_double(double a, double b) { return b < a ? b : a; }

/** @brief Returns the greater of two values, keeping the first on ties. */
static inline double max_double(double a, double b) { return a < b ? b : a; }

/** @brief Expands the bounds to include a point, initializing on the first point. */
static void include_point(datamunge_plot_RenderBounds* b, bool* first, double x, double y) {
  if (*first) {
    *b = (datamunge_plot_RenderBounds){x, x, y, y};
    *first = false;
  } else {
    b->x_min = min_double(b->x_min, x);
    b->x_max = max_double(b->x_max, x);
    b->y_min = min_double(b->y_min, y);
    b->y_max = max_double(b->y_max, y);
  }
}

datamunge_status datamunge_plot_render_bounds(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderBounds* out) {
  if (!plot->n_series) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Plot::save: plot has no series");
  datamunge_plot_RenderBounds b = {0.0, 1.0, 0.0, 1.0};
  bool first = true;
  for (size_t s = 0; s < plot->n_series; ++s) {
    const datamunge_plot_DataSeriesView* series = &plot->series[s];
    if (series->kind == DATAMUNGE_PLOT_KIND_BOX) {
      const double position = series->nx ? series->x[0] : 0.0;
      const double half = series->bar_width / 2.0;
      for (size_t i = 0; i < series->ny; ++i) {
        include_point(&b, &first, position - half, series->y[i]);
        include_point(&b, &first, position + half, series->y[i]);
      }
      continue;
    }
    for (size_t i = 0; i < series->nx; ++i) {
      include_point(&b, &first, series->x[i], series->y[i]);
      if (series->kind == DATAMUNGE_PLOT_KIND_BAR) {
        b.y_min = min_double(b.y_min, 0.0);
        const double half = series->bar_width / 2.0;
        include_point(&b, &first, series->x[i] - half, series->y[i]);
        include_point(&b, &first, series->x[i] + half, series->y[i]);
      }
    }
  }
  for (size_t i = 0; i < plot->n_ablines; ++i)
    if (plot->ablines[i].vertical) include_point(&b, &first, plot->ablines[i].value, first ? 0.0 : b.y_min);
  if (b.x_min == b.x_max) {
    b.x_min -= 1.0;
    b.x_max += 1.0;
  }
  if (b.y_min == b.y_max) {
    b.y_min -= 1.0;
    b.y_max += 1.0;
  }
  const double x_pad = 0.05 * (b.x_max - b.x_min);
  const double y_pad = 0.10 * (b.y_max - b.y_min);
  b.x_min -= x_pad;
  b.x_max += x_pad;
  b.y_min -= y_pad;
  b.y_max += y_pad;
  const datamunge_plot_PlotSettings* settings = plot->settings;
  if (settings->has_x_limits) {
    b.x_min = settings->x_min;
    b.x_max = settings->x_max;
  }
  if (settings->has_y_limits) {
    b.y_min = settings->y_min;
    b.y_max = settings->y_max;
  }
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_compute_layout(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderBounds bounds, datamunge_plot_RenderLayout* out) {
  datamunge_plot_RenderLayout layout = {90.0, 24.0, 72.0, 84.0, 0.0, 0.0, bounds};
  const datamunge_plot_PlotSettings* s = plot->settings;
  if (s->has_margins) {
    layout.left = s->margin_left;
    layout.right = s->margin_right;
    layout.top = s->margin_top;
    layout.bottom = s->margin_bottom;
  } else {
    if (plot->subtitle.size) layout.top += 24.0;
    double widest = 0.0;
    for (size_t i = 0; i < plot->n_y_tick_labels; ++i) {
      const datamunge_text label = plot->y_tick_labels[i];
      widest = max_double(widest, datamunge_plot_detail_text_width(label.data, label.size, s->tick_font_size));
    }
    const double clearance = plot->y_label.size ? 42.0 : 8.0;
    layout.left = max_double(layout.left, widest + 10.0 + clearance);
  }
  layout.plot_w = (double)s->width - layout.left - layout.right;
  layout.plot_h = (double)s->height - layout.top - layout.bottom;
  if (layout.plot_w <= 0.0 || layout.plot_h <= 0.0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Plot::save: invalid plot dimensions");
  if (s->aspect > 0.0) {
    const double xlen = bounds.x_max - bounds.x_min;
    const double ylen = bounds.y_max - bounds.y_min;
    const double y_px = layout.plot_h / ylen;
    const double x_px = layout.plot_w / xlen;
    if (y_px > s->aspect * x_px) {
      const double wanted = layout.plot_h * xlen / (s->aspect * layout.plot_w);
      const double mid = 0.5 * (bounds.y_min + bounds.y_max);
      bounds.y_min = mid - 0.5 * wanted;
      bounds.y_max = mid + 0.5 * wanted;
    } else {
      const double wanted = s->aspect * layout.plot_w * ylen / layout.plot_h;
      const double mid = 0.5 * (bounds.x_min + bounds.x_max);
      bounds.x_min = mid - 0.5 * wanted;
      bounds.x_max = mid + 0.5 * wanted;
    }
  }
  layout.bounds = bounds;
  *out = layout;
  return DATAMUNGE_OK;
}

/** @brief Rounds a scaled device dimension, preserving the unscaled zero extent. */
static double device_size(size_t logical, double scale) {
  return scale == 1.0 ? (double)logical : max_double(1.0, round((double)logical * scale));
}

datamunge_status datamunge_plot_raster_create(size_t width, size_t height,
    double scale, datamunge_plot_RGB background, datamunge_plot_Raster* out) {
  *out = (datamunge_plot_Raster){0};
  if (!isfinite(scale) || scale <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot raster scale must be finite and positive");
  const double w = device_size(width, scale), h = device_size(height, scale);
  if (w > INT_MAX || h > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot raster dimensions are too large");
  width = (size_t)w;
  height = (size_t)h;
  if (width > SIZE_MAX / 3 || (width && height > SIZE_MAX / (3 * width)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot raster is too large");
  const size_t size = width * height * 3;
  uint8_t* pixels = size ? datamunge_alloc(size) : NULL;
  if (size && !pixels) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot raster");
  *out = (datamunge_plot_Raster){pixels, width, height, scale};
  datamunge_plot_raster_fill(*out, background);
  return DATAMUNGE_OK;
}

/** @brief Maps a data x coordinate to a logical pixel column. */
static inline double map_x(datamunge_plot_RenderLayout l, double x) {
  return l.left + (x - l.bounds.x_min) / (l.bounds.x_max - l.bounds.x_min) * l.plot_w;
}

/** @brief Maps a data y coordinate to a logical pixel row. */
static inline double map_y(datamunge_plot_RenderLayout l, double y) {
  return l.top + l.plot_h - (y - l.bounds.y_min) / (l.bounds.y_max - l.bounds.y_min) * l.plot_h;
}

/** @brief Interpolates within the endpoints without overflow when they have opposite signs. */
static double lerp(double lo, double hi, double t) {
  if ((lo <= 0.0 && hi >= 0.0) || (lo >= 0.0 && hi <= 0.0)) return t * hi + (1.0 - t) * lo;
  if (t == 1.0) return hi;
  const double value = lo + t * (hi - lo);
  return hi > lo ? min_double(hi, value) : max_double(hi, value);
}

void datamunge_plot_render_ticks(const datamunge_plot_PlotView* plot, datamunge_plot_RenderLayout layout,
    bool horizontal, datamunge_plot_RenderTicks* out) {
  out->count = horizontal ? plot->n_x_tick_labels : plot->n_y_tick_labels;
  out->labels = NULL;
  out->positions = NULL;
  if (out->count) {
    out->labels = horizontal ? plot->x_tick_labels : plot->y_tick_labels;
    if (horizontal ? plot->n_x_tick_positions : plot->n_y_tick_positions)
      out->positions = horizontal ? plot->x_tick_positions : plot->y_tick_positions;
    return;
  }
  const double lo = horizontal ? layout.bounds.x_min : layout.bounds.y_min;
  const double hi = horizontal ? layout.bounds.x_max : layout.bounds.y_max;
  if (plot->settings->pretty_ticks && hi > lo) {
    const double raw = (hi - lo) / 5.0;
    const double magnitude = pow(10.0, floor(log10(raw)));
    const double fraction = raw / magnitude;
    const double nice = fraction < 1.5 ? 1.0 : fraction < 3.0 ? 2.0 : fraction < 7.0 ? 5.0 : 10.0;
    const double step = nice * magnitude;
    if (isfinite(step) && step > 0.0) {
      double v = ceil(lo / step) * step;
      while (out->count < sizeof(out->numeric) / sizeof(*out->numeric) && v <= hi + step * 1e-9) {
        const double value = fabs(v) < step * 1e-9 ? 0.0 : v;
        out->numeric[out->count++] = (datamunge_plot_RenderTick){
            horizontal ? map_x(layout, value) : map_y(layout, value), value};
        const double next = v + step;
        if (!(next > v)) break;
        v = next;
      }
      if (out->count >= 2) return;
    }
  }
  out->count = 6;
  for (size_t i = 0; i < out->count; ++i) {
    const double fraction = (double)i / 5.0;
    const double pixel = horizontal ? layout.left + layout.plot_w * fraction
                                    : layout.top + layout.plot_h - layout.plot_h * fraction;
    out->numeric[i] = (datamunge_plot_RenderTick){pixel, lerp(lo, hi, fraction)};
  }
}

datamunge_plot_RenderTick datamunge_plot_render_tick_at(const datamunge_plot_RenderTicks* ticks,
    datamunge_plot_RenderLayout layout, bool horizontal, size_t index) {
  if (!ticks->labels) return ticks->numeric[index];
  const double value = ticks->positions ? ticks->positions[index] : (double)index;
  return (datamunge_plot_RenderTick){horizontal ? map_x(layout, value) : map_y(layout, value), value};
}

/** @brief Draws a borrowed byte string at a logical baseline. */
static datamunge_status draw_text(datamunge_plot_Raster image, double x, double y,
    datamunge_text text, datamunge_plot_RGB color, double px, datamunge_plot_TextAnchor anchor, bool vertical) {
  return datamunge_plot_raster_text(image, x, y, text.data, text.size, color, px, anchor, vertical);
}

/** @brief Writes a fixed-three-place tick label and removes redundant fractional digits. */
datamunge_status datamunge_plot_render_format_tick(double value, char* buffer, size_t capacity, datamunge_text* out) {
  const int n = datamunge_text_snprintf(buffer, capacity, "%.3f", value);
  if (n < 0) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not format plot tick label");
  if ((size_t)n >= capacity)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot tick label is too large");
  size_t size = (size_t)n;
  while (size && buffer[size - 1] == '0') --size;
  if (size && buffer[size - 1] == '.') --size;
  *out = size == 2 && buffer[0] == '-' && buffer[1] == '0' ? datamunge_text_n("0", 1)
                                                          : datamunge_text_n(buffer, size);
  return DATAMUNGE_OK;
}

/** @brief Draws x or y tick labels, including ticks outside the visible rectangle. */
static datamunge_status draw_ticks(datamunge_plot_Raster image, datamunge_plot_RenderLayout layout,
    const datamunge_plot_RenderTicks* ticks, bool horizontal, const datamunge_plot_PlotSettings* s) {
  const double px = s->tick_font_size;
  for (size_t i = 0; i < ticks->count; ++i) {
    const datamunge_plot_RenderTick tick = datamunge_plot_render_tick_at(ticks, layout, horizontal, i);
    char buffer[DBL_MAX_10_EXP + 16];
    datamunge_text label;
    if (ticks->labels) label = ticks->labels[i];
    else DATAMUNGE_TRY(datamunge_plot_render_format_tick(tick.value, buffer, sizeof(buffer), &label));
    const double x = horizontal ? tick.pixel : layout.left - 10.0;
    const double y = horizontal ? layout.top + layout.plot_h + 6.0 + 1.5 * px : tick.pixel + 0.35 * px;
    DATAMUNGE_TRY(draw_text(image, x, y, label, s->axis_color, px,
        horizontal ? DATAMUNGE_PLOT_TEXT_MIDDLE : DATAMUNGE_PLOT_TEXT_END, false));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws grid lines and axes before any annotation or data layers. */
static datamunge_status draw_axes(datamunge_plot_Raster image, const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout l) {
  const datamunge_plot_PlotSettings* s = plot->settings;
  const double right = l.left + l.plot_w;
  const double bottom = l.top + l.plot_h;
  datamunge_plot_RenderTicks x_ticks, y_ticks;
  datamunge_plot_render_ticks(plot, l, true, &x_ticks);
  datamunge_plot_render_ticks(plot, l, false, &y_ticks);
  if (s->show_grid) {
    for (size_t i = 0; i < x_ticks.count; ++i) {
      const double x = datamunge_plot_render_tick_at(&x_ticks, l, true, i).pixel;
      if (x >= l.left - 0.5 && x <= right + 0.5)
        datamunge_plot_raster_line(image, x, l.top, x, bottom, s->grid_color, 1.0);
    }
    for (size_t i = 0; i < y_ticks.count; ++i) {
      const double y = datamunge_plot_render_tick_at(&y_ticks, l, false, i).pixel;
      if (y >= l.top - 0.5 && y <= bottom + 0.5)
        datamunge_plot_raster_line(image, l.left, y, right, y, s->grid_color, 1.0);
    }
  }
  datamunge_plot_raster_line(image, l.left, bottom, right, bottom, s->axis_color, 2.0);
  datamunge_plot_raster_line(image, l.left, l.top, l.left, bottom, s->axis_color, 2.0);
  DATAMUNGE_TRY(draw_ticks(image, l, &x_ticks, true, s));
  return draw_ticks(image, l, &y_ticks, false, s);
}

/** @brief Draws a logical marker. A cross uses the caller's two stroke dimensions. */
static datamunge_status draw_marker(datamunge_plot_Raster image, datamunge_plot_MarkerShape shape,
    double cx, double cy, double r, double cross_radius, double cross_stroke, datamunge_plot_RGB color) {
  switch (shape) {
    case DATAMUNGE_PLOT_MARKER_CIRCLE:
      datamunge_plot_raster_circle(image, cx, cy, r, color);
      break;
    case DATAMUNGE_PLOT_MARKER_CROSS: {
      const double h = cross_radius;
      datamunge_plot_raster_line(image, cx - h, cy - h, cx + h, cy + h, color, cross_stroke);
      datamunge_plot_raster_line(image, cx - h, cy + h, cx + h, cy - h, color, cross_stroke);
      break;
    }
    case DATAMUNGE_PLOT_MARKER_SQUARE: {
      const double h = 0.886 * r;
      const double x[] = {cx - h, cx + h, cx + h, cx - h};
      const double y[] = {cy - h, cy - h, cy + h, cy + h};
      return datamunge_plot_raster_polygon(image, x, y, 4, color);
    }
    case DATAMUNGE_PLOT_MARKER_TRIANGLE: {
      const double h = 1.35 * r;
      const double x[] = {cx, cx + 0.866 * h, cx - 0.866 * h};
      const double y[] = {cy - h, cy + 0.5 * h, cy + 0.5 * h};
      return datamunge_plot_raster_polygon(image, x, y, 3, color);
    }
    case DATAMUNGE_PLOT_MARKER_DIAMOND: {
      const double h = 1.25 * r;
      const double x[] = {cx, cx + h, cx, cx - h};
      const double y[] = {cy - h, cy, cy + h, cy};
      return datamunge_plot_raster_polygon(image, x, y, 4, color);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Fills logical integer pixels with a color and its own alpha. */
static void fill_rect(datamunge_plot_Raster image, int x0, int y0, int x1, int y1, datamunge_plot_RGB color) {
  datamunge_plot_raster_rect(image, x0, y0, x1, y1, color, color.alpha < 1.0 ? color.alpha : 1.0);
}

/** @brief Draws a series edge from two indices in data coordinates. */
static void draw_edge(datamunge_plot_Raster image, const datamunge_plot_DataSeriesView* s,
    datamunge_plot_RenderLayout l, size_t a, size_t b) {
  datamunge_plot_raster_line(image, map_x(l, s->x[a]), map_y(l, s->y[a]), map_x(l, s->x[b]),
      map_y(l, s->y[b]), s->color, s->stroke_width);
}

/** @brief Draws a box, its median and whiskers, then the outliers over the fills. */
static datamunge_status draw_box(datamunge_plot_Raster image, const datamunge_plot_DataSeriesView* s,
    datamunge_plot_RenderLayout l, datamunge_plot_RGB background) {
  if (!s->nx || s->ny < 5) return DATAMUNGE_OK;
  const double position = s->x[0], half = s->bar_width / 2.0;
  const double cx = map_x(l, position);
  const double left = map_x(l, position - half), right = map_x(l, position + half);
  const double cap_left = map_x(l, position - half / 2.0), cap_right = map_x(l, position + half / 2.0);
  const double lo = map_y(l, s->y[0]), q1 = map_y(l, s->y[1]), median = map_y(l, s->y[2]);
  const double q3 = map_y(l, s->y[3]), hi = map_y(l, s->y[4]);
  const double shade = 1.0 - 0.35;
  const datamunge_plot_RGB ink = {(int)lround(s->color.r * shade), (int)lround(s->color.g * shade),
      (int)lround(s->color.b * shade), s->color.alpha};
  datamunge_plot_RGB fill = s->color;
  fill.alpha = 0.55 * min_double(max_double(fill.alpha, 0.0), 1.0);
  const double x[] = {left, right, right, left};
  const double y[] = {q3, q3, q1, q1};
  DATAMUNGE_TRY(datamunge_plot_raster_polygon(image, x, y, 4, fill));
  datamunge_plot_raster_line(image, cx, lo, cx, q1, ink, 1.5);
  datamunge_plot_raster_line(image, cx, q3, cx, hi, ink, 1.5);
  datamunge_plot_raster_line(image, cap_left, lo, cap_right, lo, ink, 1.5);
  datamunge_plot_raster_line(image, cap_left, hi, cap_right, hi, ink, 1.5);
  for (size_t i = 0; i < 4; ++i) {
    const size_t next = (i + 1) % 4;
    datamunge_plot_raster_line(image, x[i], y[i], x[next], y[next], ink, 1.5);
  }
  datamunge_plot_raster_line(image, left, median, right, median, ink, 2.5);
  for (size_t i = 5; i < s->ny; ++i) {
    const double outlier = map_y(l, s->y[i]);
    datamunge_plot_raster_circle(image, cx, outlier, 3.6, ink);
    datamunge_plot_raster_circle(image, cx, outlier, 2.4, background);
  }
  return DATAMUNGE_OK;
}

/** @brief Fills a data polygon after converting its vertices to logical pixels. */
static datamunge_status draw_filled_polygon(datamunge_plot_Raster image,
    const datamunge_plot_DataSeriesView* s, datamunge_plot_RenderLayout l) {
  if (s->nx < 3) return DATAMUNGE_OK;
  double local[64];
  double* xy = local;
  if (s->nx > sizeof(local) / sizeof(*local) / 2) {
    if (s->nx > SIZE_MAX / sizeof(*xy) / 2)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot polygon vertices are too large");
    xy = datamunge_alloc(s->nx * sizeof(*xy) * 2);
    if (!xy) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot polygon vertices");
  }
  double* y = xy + s->nx;
  for (size_t i = 0; i < s->nx; ++i) {
    xy[i] = map_x(l, s->x[i]);
    y[i] = map_y(l, s->y[i]);
  }
  const datamunge_status st = datamunge_plot_raster_polygon(image, xy, y, s->nx, s->color);
  if (xy != local) datamunge_free(xy);
  return st;
}

/** @brief Draws one data layer, preserving the legacy primitive order and individual opacity. */
static datamunge_status draw_series(datamunge_plot_Raster image, const datamunge_plot_DataSeriesView* s,
    datamunge_plot_RenderLayout l, datamunge_plot_RGB background) {
  switch (s->kind) {
    case DATAMUNGE_PLOT_KIND_LINE:
      for (size_t i = 1; i < s->nx; ++i) draw_edge(image, s, l, i - 1, i);
      break;
    case DATAMUNGE_PLOT_KIND_SEGMENT:
      for (size_t i = 1; i < s->nx; i += 2) draw_edge(image, s, l, i - 1, i);
      break;
    case DATAMUNGE_PLOT_KIND_POLYGON:
      if (s->filled) return draw_filled_polygon(image, s, l);
      for (size_t i = 0; i < s->nx; ++i) draw_edge(image, s, l, i, (i + 1) % s->nx);
      break;
    case DATAMUNGE_PLOT_KIND_SCATTER: {
      const double r = max_double(1.0, s->marker_size);
      for (size_t i = 0; i < s->nx; ++i) {
        const datamunge_plot_RGB color = s->n_point_colors ? s->point_colors[i % s->n_point_colors] : s->color;
        DATAMUNGE_TRY(draw_marker(image, s->marker_shape, map_x(l, s->x[i]), map_y(l, s->y[i]),
            r, 1.15 * r, max_double(1.2, 0.45 * r), color));
      }
      break;
    }
    case DATAMUNGE_PLOT_KIND_BAR:
      for (size_t i = 0; i < s->nx; ++i) {
        const int left = (int)lround(map_x(l, s->x[i] - s->bar_width / 2.0));
        const int right = (int)lround(map_x(l, s->x[i] + s->bar_width / 2.0));
        const int y0 = (int)lround(map_y(l, 0.0));
        const int y1 = (int)lround(map_y(l, s->y[i]));
        fill_rect(image, left, y0, right, y1, s->color);
      }
      break;
    case DATAMUNGE_PLOT_KIND_BOX:
      return draw_box(image, s, l, background);
    case DATAMUNGE_PLOT_KIND_TEXT:
      if (s->nx) {
        const datamunge_plot_TextAnchor anchor = s->text_hjust < 0.25 ? DATAMUNGE_PLOT_TEXT_START
            : s->text_hjust > 0.75 ? DATAMUNGE_PLOT_TEXT_END : DATAMUNGE_PLOT_TEXT_MIDDLE;
        return draw_text(image, map_x(l, s->x[0]), map_y(l, s->y[0]) + 0.35 * s->marker_size,
            s->label, s->color, s->marker_size, anchor, false);
      }
      break;
  }
  return DATAMUNGE_OK;
}

/** @brief True for a labelled layer that contributes an automatic legend row. */
static bool legend_series(const datamunge_plot_DataSeriesView* s) {
  return s->label.size && s->kind != DATAMUNGE_PLOT_KIND_TEXT;
}

/** @brief Draws the background, swatches or markers, and labels of the plot legend. */
static datamunge_status draw_legend(datamunge_plot_Raster image, const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout l) {
  const bool manual = plot->n_legend != 0;
  const size_t n = manual ? plot->n_legend : plot->n_series;
  size_t rows = 0;
  double widest = 0.0;
  bool markers = false;
  for (size_t i = 0; i < n; ++i) {
    datamunge_text label;
    if (manual) label = plot->legend_labels[i];
    else {
      const datamunge_plot_DataSeriesView* s = &plot->series[i];
      if (!legend_series(s)) continue;
      label = s->label;
      if (s->kind == DATAMUNGE_PLOT_KIND_SCATTER && s->marker_shape != DATAMUNGE_PLOT_MARKER_CIRCLE) markers = true;
    }
    widest = max_double(widest, datamunge_plot_detail_text_width(label.data, label.size, 12.0));
    ++rows;
  }
  if (!rows) return DATAMUNGE_OK;

  const double scale = min_double(1.0, l.plot_w / 64.0);
  const double span = min_double(max_double(140.0 * scale, widest + 38.0 * scale), l.plot_w - 8.0 * scale);
  const double available = max_double(0.0, span - 38.0 * scale);
  const double font_px = widest > 0.0 ? 12.0 * min_double(1.0, available / widest) : 12.0;
  const double x = l.left + l.plot_w - span;
  const double backing_x = x - 8.0 * scale;
  const double backing_width = span + 2.0 * scale;
  int y = (int)l.top;
  datamunge_plot_raster_rect(image, (int)backing_x, y - 18, (int)(backing_x + backing_width) - 1,
      y - 18 + 20 * (int)rows + 5, plot->settings->background, 0.85);
  for (size_t i = 0; i < n; ++i) {
    datamunge_text label;
    datamunge_plot_RGB color;
    if (manual) {
      label = plot->legend_labels[i];
      color = plot->legend_colors[i];
    } else {
      const datamunge_plot_DataSeriesView* s = &plot->series[i];
      if (!legend_series(s)) continue;
      label = s->label;
      color = s->color;
    }
    if (markers && plot->series[i].kind == DATAMUNGE_PLOT_KIND_SCATTER) {
      DATAMUNGE_TRY(draw_marker(image, plot->series[i].marker_shape, x + 9.0 * scale, y - 8, 4.5, 5.0, 2.0, color));
    } else {
      fill_rect(image, (int)x, y - 12, (int)(x + 18.0 * scale), y - 4, color);
    }
    DATAMUNGE_TRY(draw_text(image, x + 26.0 * scale, y - 4, label, plot->settings->axis_color,
        font_px, DATAMUNGE_PLOT_TEXT_START, false));
    y += 20;
  }
  return DATAMUNGE_OK;
}

/** @brief Paints one scene into its allocated raster. Reference lines only influence the bounds. */
static datamunge_status draw_plot(datamunge_plot_Raster image, const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout l) {
  const datamunge_plot_PlotSettings* s = plot->settings;
  if (!s->hide_axes) DATAMUNGE_TRY(draw_axes(image, plot, l));
  const double mid_x = (double)s->width / 2.0;
  DATAMUNGE_TRY(draw_text(image, mid_x, 36.0, plot->title, s->axis_color, 24.0, DATAMUNGE_PLOT_TEXT_MIDDLE, false));
  DATAMUNGE_TRY(draw_text(image, mid_x, 60.0, plot->subtitle, s->axis_color, 16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, false));
  if (!s->hide_axes) {
    DATAMUNGE_TRY(draw_text(image, mid_x, (double)s->height - 20.0, plot->x_label,
        s->axis_color, 16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, false));
    DATAMUNGE_TRY(draw_text(image, 24.0, (double)s->height / 2.0, plot->y_label,
        s->axis_color, 16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, true));
  }
  for (size_t i = 0; i < plot->n_series; ++i)
    DATAMUNGE_TRY(draw_series(image, &plot->series[i], l, s->background));
  return draw_legend(image, plot, l);
}

datamunge_status datamunge_plot_raster_plot(const datamunge_plot_PlotView* plot,
    const datamunge_plot_RenderBounds* bounds, double scale, datamunge_plot_Raster* out) {
  *out = (datamunge_plot_Raster){0};
  datamunge_plot_RenderBounds extent;
  if (bounds) extent = *bounds;
  else DATAMUNGE_TRY(datamunge_plot_render_bounds(plot, &extent));
  datamunge_plot_RenderLayout layout;
  DATAMUNGE_TRY(datamunge_plot_compute_layout(plot, extent, &layout));

  datamunge_plot_Raster image;
  DATAMUNGE_TRY(datamunge_plot_raster_create(plot->settings->width, plot->settings->height,
      scale, plot->settings->background, &image));
  const datamunge_status status = draw_plot(image, plot, layout);
  if (status == DATAMUNGE_OK) *out = image;
  else datamunge_free(image.pixels);
  return status;
}

/** @brief Creates a white grid canvas and paints its title band before tiling. */
static datamunge_status create_grid(datamunge_plot_RasterGrid grid, size_t count, datamunge_plot_Raster* out) {
  *out = (datamunge_plot_Raster){0};
  if (!grid.rows || !grid.cols || (count && (count - 1) / grid.cols >= grid.rows) || grid.title_band < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid plot raster grid");
  if (grid.width > INT_MAX || grid.height > INT_MAX || grid.rows > INT_MAX || grid.cols > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot raster grid is too large");
  const datamunge_plot_RGB white = {255, 255, 255, 1.0};
  datamunge_plot_Raster image;
  DATAMUNGE_TRY(datamunge_plot_raster_create(grid.width, grid.height, grid.scale, white, &image));
  if (grid.title.size && grid.title_band > 0) {
    const datamunge_plot_RGB ink = {55, 65, 81, 1.0};
    const datamunge_status status = draw_text(image, (double)grid.width / 2.0, grid.title_band * 0.7,
        grid.title, ink, 24.0, DATAMUNGE_PLOT_TEXT_MIDDLE, false);
    if (status != DATAMUNGE_OK) {
      datamunge_free(image.pixels);
      return status;
    }
  }
  *out = image;
  return DATAMUNGE_OK;
}

/** @brief Fits a panel into its cell at the grid's device scale. */
static void tile_panel(datamunge_plot_RasterGrid grid, datamunge_plot_Raster out,
    datamunge_plot_RasterView panel, size_t index) {
  const int band = grid.title.size ? grid.title_band : 0;
  const int cell_w = (int)(grid.width / grid.cols);
  const int cell_h = ((int)grid.height - band) / (int)grid.rows;
  const int col = (int)(index % grid.cols);
  const int row = (int)(index / grid.cols);
  int x0, x1, y0, y1;
  datamunge_plot_raster_device_span(out.scale, col * cell_w, (col + 1) * cell_w - 1, &x0, &x1);
  datamunge_plot_raster_device_span(out.scale, band + row * cell_h, band + (row + 1) * cell_h - 1, &y0, &y1);
  datamunge_plot_raster_blit(panel, out, x0, y0, x1 - x0 + 1, y1 - y0 + 1, 1.0, 0.0, 0.0);
}

datamunge_status datamunge_plot_raster_grid(datamunge_plot_RasterGrid grid,
    const datamunge_plot_PlotView* const* panels, const datamunge_plot_RenderBounds* bounds,
    size_t count, datamunge_plot_Raster* out) {
  *out = (datamunge_plot_Raster){0};
  datamunge_plot_Raster image;
  DATAMUNGE_TRY(create_grid(grid, count, &image));
  for (size_t i = 0; i < count; ++i) {
    datamunge_plot_Raster panel;
    const datamunge_status status = datamunge_plot_raster_plot(panels[i], bounds ? &bounds[i] : NULL, grid.scale, &panel);
    if (status != DATAMUNGE_OK) {
      datamunge_free(image.pixels);
      return status;
    }
    const datamunge_plot_RasterView pixels = {
      panel.pixels, panel.width * panel.height * 3, panel.width, panel.height, panel.scale};
    tile_panel(grid, image, pixels, i);
    datamunge_free(panel.pixels);
  }
  *out = image;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_raster_tile(datamunge_plot_RasterGrid grid,
    const datamunge_plot_RasterView* panels, size_t count, datamunge_plot_Raster* out) {
  DATAMUNGE_TRY(create_grid(grid, count, out));
  for (size_t i = 0; i < count; ++i) tile_panel(grid, *out, panels[i], i);
  return DATAMUNGE_OK;
}
