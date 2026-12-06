/** @file svg_writer.c
 *  @brief SVG traversal and emission over the native plot geometry.
 */
#include "svg_writer.h"

#include "../cmu_serif_font_data.h"
#include "raster_text.h"
#include "text.h"

#include <datamunge/base/alloc.h>

#include <float.h>
#include <locale.h>
#include <stdarg.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

/** @brief Appends an SVG literal without computing its length at runtime. */
#define SVG_LITERAL(out, literal) datamunge_text_append((out), datamunge_text_n((literal), sizeof(literal) - 1))

/** @brief Appends a complete small SVG element with one formatting pass in a dot-radix locale.
 *  A different process radix or an oversized element uses the locale-independent text formatter.
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static void svg_format(datamunge_text_buffer* out, const char* format, ...) {
  if (out->failed) return;
  va_list args;
  va_start(args, format);
  const char* radix = localeconv()->decimal_point;
  if (radix[0] == '.' && radix[1] == '\0') {
    char buffer[512];
    va_list copy;
    va_copy(copy, args);
    const int count = vsnprintf(buffer, sizeof(buffer), format, copy);
    va_end(copy);
    if (count >= 0 && (size_t)count < sizeof(buffer)) {
      datamunge_text_append(out, datamunge_text_n(buffer, (size_t)count));
      va_end(args);
      return;
    }
  }
  datamunge_text_vappendf(out, format, args);
  va_end(args);
}

/** @brief An SVG body and the set of embedded font glyphs it references. */
typedef struct Writer {
  datamunge_text_buffer body; /**< Rendered elements, excluding root wrapper and defs. */
  uint64_t used[(DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT + 63) / 64]; /**< Glyph indexes in sorted bit order. */
} Writer;

/** @brief Returns the lesser value, keeping the first on ties. */
static inline double min_double(double a, double b) { return b < a ? b : a; }
/** @brief Returns the greater value, keeping the first on ties. */
static inline double max_double(double a, double b) { return a < b ? b : a; }
/** @brief Returns opacity saturated into the unit interval. */
static double opacity(double a) { return min_double(max_double(a, 0.0), 1.0); }
/** @brief Maps an x value to a logical pixel column. */
static inline double map_x(datamunge_plot_RenderLayout l, double x) {
  return l.left + (x - l.bounds.x_min) / (l.bounds.x_max - l.bounds.x_min) * l.plot_w;
}
/** @brief Maps a y value to a logical pixel row. */
static inline double map_y(datamunge_plot_RenderLayout l, double y) {
  return l.top + l.plot_h - (y - l.bounds.y_min) / (l.bounds.y_max - l.bounds.y_min) * l.plot_h;
}
/** @brief Clamps an RGB component to the CSS numeric channel range. */
static int channel(int x) { return x < 0 ? 0 : x > 255 ? 255 : x; }
/** @brief Formats a clamped RGB color including the rgb() wrapper. */
static void css_color(char out[17], datamunge_plot_RGB color) {
  snprintf(out, 17, "rgb(%d,%d,%d)", channel(color.r), channel(color.g), channel(color.b));
}

/** @brief Marks one in-range glyph whose outline is referenced by the body. */
static void mark_glyph(Writer* writer, size_t index) {
  writer->used[index / 64] |= UINT64_C(1) << (index % 64);
}

/** @brief Escapes a borrowed label to use in the invisible SVG text element. */
static void append_xml(datamunge_text_buffer* out, datamunge_text label) {
  size_t begin = 0;
  for (size_t i = 0; i < label.size; ++i) {
    datamunge_text escaped;
    switch (label.data[i]) {
      case '&': escaped = datamunge_text_n("&amp;", 5); break;
      case '<': escaped = datamunge_text_n("&lt;", 4); break;
      case '>': escaped = datamunge_text_n("&gt;", 4); break;
      case '"': escaped = datamunge_text_n("&quot;", 6); break;
      case '\'': escaped = datamunge_text_n("&apos;", 6); break;
      default: continue;
    }
    datamunge_text_append(out, datamunge_text_n(label.data + begin, i - begin));
    datamunge_text_append(out, escaped);
    begin = i + 1;
  }
  datamunge_text_append(out, datamunge_text_n(label.data + begin, label.size - begin));
}

/** @brief Writes a small signed font coordinate followed by its SVG separator. */
static char* glyph_coordinate(char* out, int value) {
  if (value < 0) {
    *out++ = '-';
    value = -value; /* Table values are int16_t. */
  }
  char digits[5];
  char* end = digits + sizeof(digits);
  char* start = end;
  do {
    *--start = (char)('0' + value % 10);
    value /= 10;
  } while (value);
  const size_t length = (size_t)(end - start);
  memcpy(out, start, length);
  out += length;
  *out++ = ' ';
  return out;
}

/** @brief Emits one embedded glyph path in font units. */
static void glyph_path(datamunge_text_buffer* out, size_t index) {
  const datamunge_plot_CmuSerifGlyph* glyph = &datamunge_plot_cmu_serif_glyphs[index];
  const int16_t* points = datamunge_plot_cmu_serif_points + 2U * glyph->point_begin;
  const char commands[] = {'M', 'L', 'Q', 'C', 'Z'};
  const unsigned char counts[] = {1, 1, 2, 3, 0};
  svg_format(out, "    <path id=\"dm-g-%zu\" d=\"", index);
  for (uint32_t i = 0; i < glyph->op_count; ++i) {
    const uint8_t op = datamunge_plot_cmu_serif_ops[glyph->op_begin + i];
    char command[1 + 3 * 2 * 7];
    char* next = command;
    *next++ = commands[op];
    for (unsigned j = 0; j < counts[op]; ++j, points += 2) {
      next = glyph_coordinate(next, points[0]);
      next = glyph_coordinate(next, points[1]);
    }
    datamunge_text_append(out, datamunge_text_n(command, (size_t)(next - command)));
  }
  SVG_LITERAL(out, "\"/>\n");
}

/** @brief Emits the referenced glyph definitions in ascending index order. */
static void glyph_defs(datamunge_text_buffer* out, const Writer* writer) {
  bool opened = false;
  for (size_t index = 0; index < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT; ++index) {
    if (!(writer->used[index / 64] & (UINT64_C(1) << (index % 64)))) continue;
    if (!opened) SVG_LITERAL(out, "  <defs>\n");
    opened = true;
    glyph_path(out, index);
  }
  if (opened) SVG_LITERAL(out, "  </defs>\n");
}

/** @brief Renders searchable SVG text and the corresponding anchored glyph outlines. */
static datamunge_status svg_text(Writer* writer, double x, double y, datamunge_text text,
    double px, datamunge_plot_TextAnchor anchor, const char* fill, bool vertical) {
  if (!text.size || writer->body.failed) return DATAMUNGE_OK;
  size_t indices_local[64];
  double offsets_local[64];
  size_t* indices = indices_local;
  double* offsets = offsets_local;
  if (text.size > sizeof(indices_local) / sizeof(*indices_local)) {
    if (text.size > SIZE_MAX / sizeof(*indices) || text.size > SIZE_MAX / sizeof(*offsets))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SVG text layout is too large");
    indices = datamunge_alloc(text.size * sizeof(*indices));
    offsets = datamunge_alloc(text.size * sizeof(*offsets));
    if (!indices || !offsets) {
      datamunge_free(indices);
      datamunge_free(offsets);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate SVG text layout");
    }
  }
  double advance;
  const size_t count = datamunge_plot_detail_layout_glyphs(text.data, text.size, indices, offsets, &advance);
  const double scale = px / DATAMUNGE_PLOT_CMU_SERIF_UNITS_PER_EM;
  const double width = advance * scale;
  const double shift = anchor == DATAMUNGE_PLOT_TEXT_MIDDLE ? -width / 2.0
      : anchor == DATAMUNGE_PLOT_TEXT_END ? -width : 0.0;

  datamunge_text_buffer* out = &writer->body;
  svg_format(out, "  <text x=\"%g\" y=\"%g\" font-size=\"%g\" opacity=\"0\"", x, y, px);
  if (vertical) svg_format(out, " transform=\"rotate(-90 %g %g)\"", x, y);
  if (anchor != DATAMUNGE_PLOT_TEXT_START)
    svg_format(out, " text-anchor=\"%s\"", anchor == DATAMUNGE_PLOT_TEXT_MIDDLE ? "middle" : "end");
  SVG_LITERAL(out, ">");
  append_xml(out, text);
  SVG_LITERAL(out, "</text>\n");
  svg_format(out, "  <g aria-hidden=\"true\" fill=\"%s\" transform=\"translate(%g %g)", fill, x, y);
  if (vertical) SVG_LITERAL(out, " rotate(-90)");
  SVG_LITERAL(out, "\">");
  for (size_t i = 0; i < count && !out->failed; ++i) {
    if (!datamunge_plot_cmu_serif_glyphs[indices[i]].op_count) continue;
    mark_glyph(writer, indices[i]);
    svg_format(out, "<use href=\"#dm-g-%zu\" transform=\"matrix(%g 0 0 %g %g 0)\"/>",
        indices[i], scale, -scale, shift + offsets[i] * scale);
  }
  SVG_LITERAL(out, "</g>\n");
  if (indices != indices_local) {
    datamunge_free(indices);
    datamunge_free(offsets);
  }
  return DATAMUNGE_OK;
}

/** @brief Writes an SVG stroke with the standard plot attribute order. */
static void svg_line(datamunge_text_buffer* out, double x0, double y0, double x1, double y1,
    const char* color, double stroke) {
  svg_format(out,
      "  <line x1=\"%g\" y1=\"%g\" x2=\"%g\" y2=\"%g\" stroke=\"%s\" stroke-width=\"%g\"/>\n",
      x0, y0, x1, y1, color, stroke);
}

/** @brief Writes all label text for one axis. */
static datamunge_status svg_ticks(Writer* writer, datamunge_plot_RenderLayout l,
    const datamunge_plot_RenderTicks* ticks, bool horizontal, double px, const char* ink) {
  for (size_t i = 0; i < ticks->count && !writer->body.failed; ++i) {
    const datamunge_plot_RenderTick tick = datamunge_plot_render_tick_at(ticks, l, horizontal, i);
    char buffer[DBL_MAX_10_EXP + 16];
    datamunge_text label;
    if (ticks->labels) label = ticks->labels[i];
    else DATAMUNGE_TRY(datamunge_plot_render_format_tick(tick.value, buffer, sizeof(buffer), &label));
    const double x = horizontal ? tick.pixel : l.left - 10.0;
    const double y = horizontal ? l.top + l.plot_h + 6.0 + 1.5 * px : tick.pixel + 0.35 * px;
    DATAMUNGE_TRY(svg_text(writer, x, y, label, px,
        horizontal ? DATAMUNGE_PLOT_TEXT_MIDDLE : DATAMUNGE_PLOT_TEXT_END, ink, false));
  }
  return DATAMUNGE_OK;
}

/** @brief Writes the background, grid, axes and annotations before the data layers. */
static datamunge_status svg_axes(Writer* writer, const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout l) {
  const datamunge_plot_PlotSettings* s = plot->settings;
  datamunge_text_buffer* out = &writer->body;
  char bg[17], ink[17], grid[17];
  css_color(bg, s->background);
  css_color(ink, s->axis_color);
  css_color(grid, s->grid_color);
  svg_format(out, "  <rect width=\"100%%\" height=\"100%%\" fill=\"%s\"/>\n", bg);
  if (!s->hide_axes) {
    const double right = l.left + l.plot_w, bottom = l.top + l.plot_h;
    datamunge_plot_RenderTicks xt, yt;
    datamunge_plot_render_ticks(plot, l, true, &xt);
    datamunge_plot_render_ticks(plot, l, false, &yt);
    if (s->show_grid) {
      for (size_t i = 0; i < xt.count && !out->failed; ++i) {
        const double x = datamunge_plot_render_tick_at(&xt, l, true, i).pixel;
        if (x >= l.left - 0.5 && x <= right + 0.5)
          svg_line(out, x, l.top, x, bottom, grid, 1.0);
      }
      for (size_t i = 0; i < yt.count && !out->failed; ++i) {
        const double y = datamunge_plot_render_tick_at(&yt, l, false, i).pixel;
        if (y >= l.top - 0.5 && y <= bottom + 0.5)
          svg_line(out, l.left, y, right, y, grid, 1.0);
      }
    }
    svg_line(out, l.left, bottom, right, bottom, ink, 2.0);
    svg_line(out, l.left, l.top, l.left, bottom, ink, 2.0);
    DATAMUNGE_TRY(svg_ticks(writer, l, &xt, true, s->tick_font_size, ink));
    DATAMUNGE_TRY(svg_ticks(writer, l, &yt, false, s->tick_font_size, ink));
  }
  const double mid_x = (double)s->width / 2.0;
  DATAMUNGE_TRY(svg_text(writer, mid_x, 36.0, plot->title, 24.0, DATAMUNGE_PLOT_TEXT_MIDDLE, ink, false));
  DATAMUNGE_TRY(svg_text(writer, mid_x, 60.0, plot->subtitle, 16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, ink, false));
  if (!s->hide_axes) {
    DATAMUNGE_TRY(svg_text(writer, mid_x, (double)s->height - 20.0, plot->x_label,
        16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, ink, false));
    DATAMUNGE_TRY(svg_text(writer, 24.0, (double)s->height / 2.0, plot->y_label,
        16.0, DATAMUNGE_PLOT_TEXT_MIDDLE, ink, true));
  }
  return DATAMUNGE_OK;
}

/** @brief Writes reference lines, clipped to the plotting rectangle. */
static void svg_reference(datamunge_text_buffer* out, const datamunge_plot_ABLine* line,
    datamunge_plot_RenderLayout l) {
  const datamunge_plot_RenderBounds b = l.bounds;
  double x0, y0, x1, y1;
  if (line->vertical) {
    if (!(line->value >= b.x_min && line->value <= b.x_max)) return;
    x0 = x1 = map_x(l, line->value);
    y0 = l.top;
    y1 = l.top + l.plot_h;
  } else {
    double xa = b.x_min, xb = b.x_max;
    if (line->slope == 0.0) {
      if (!(line->value >= b.y_min && line->value <= b.y_max)) return;
    } else {
      double xl = (b.y_min - line->value) / line->slope;
      double xu = (b.y_max - line->value) / line->slope;
      if (xl > xu) {
        const double swap = xl;
        xl = xu;
        xu = swap;
      }
      xa = max_double(xa, xl);
      xb = min_double(xb, xu);
      if (!(xa < xb)) return;
    }
    x0 = map_x(l, xa);
    x1 = map_x(l, xb);
    y0 = map_y(l, line->value + line->slope * xa);
    y1 = map_y(l, line->value + line->slope * xb);
  }
  char color[17];
  css_color(color, line->color);
  svg_line(out, x0, y0, x1, y1, color, line->stroke_width);
}

/** @brief Appends a logical marker vertex and its trailing separator. */
static inline void append_point(datamunge_text_buffer* out, double x, double y) {
  svg_format(out, "%g,%g ", x, y);
}

/** @brief Emits a glyph-shaped scatter point or a legend key. */
static void svg_marker(datamunge_text_buffer* out, datamunge_plot_MarkerShape shape,
    double cx, double cy, double r, datamunge_plot_RGB color) {
  char css[17];
  css_color(css, color);
  const double alpha = opacity(color.alpha);
  if (shape == DATAMUNGE_PLOT_MARKER_CIRCLE) {
    svg_format(out, "  <circle cx=\"%g\" cy=\"%g\" r=\"%g\" fill=\"%s\"", cx, cy, r, css);
  } else if (shape == DATAMUNGE_PLOT_MARKER_CROSS) {
    const double h = 1.15 * r;
    svg_format(out,
        "  <path d=\"M%g,%gL%g,%gM%g,%gL%g,%g\" stroke=\"%s\" stroke-width=\"%g\" fill=\"none\"",
        cx - h, cy - h, cx + h, cy + h, cx - h, cy + h, cx + h, cy - h, css, max_double(1.2, 0.45 * r));
  } else {
    SVG_LITERAL(out, "  <polygon points=\"");
    if (shape == DATAMUNGE_PLOT_MARKER_SQUARE) {
      const double h = 0.886 * r;
      append_point(out, cx - h, cy - h);
      append_point(out, cx + h, cy - h);
      append_point(out, cx + h, cy + h);
      append_point(out, cx - h, cy + h);
    } else if (shape == DATAMUNGE_PLOT_MARKER_TRIANGLE) {
      const double h = 1.35 * r;
      append_point(out, cx, cy - h);
      append_point(out, cx + 0.866 * h, cy + 0.5 * h);
      append_point(out, cx - 0.866 * h, cy + 0.5 * h);
    } else if (shape == DATAMUNGE_PLOT_MARKER_DIAMOND) {
      const double h = 1.25 * r;
      append_point(out, cx, cy - h);
      append_point(out, cx + h, cy);
      append_point(out, cx, cy + h);
      append_point(out, cx - h, cy);
    }
    svg_format(out, "\" fill=\"%s\"", css);
  }
  if (alpha < 1.0)
    svg_format(out, shape == DATAMUNGE_PLOT_MARKER_CROSS ? " stroke-opacity=\"%g\"" : " fill-opacity=\"%g\"", alpha);
  SVG_LITERAL(out, "/>\n");
}

/** @brief Emits a box, whiskers, caps, median, then open outlier circles. */
static void svg_box(datamunge_text_buffer* out, const datamunge_plot_DataSeriesView* s,
    datamunge_plot_RenderLayout l, const char* fill) {
  if (!s->nx || s->ny < 5) return;
  const double position = s->x[0], half = s->bar_width / 2.0;
  const double cx = map_x(l, position);
  const double left = map_x(l, position - half), right = map_x(l, position + half);
  const double cap_left = map_x(l, position - half / 2.0), cap_right = map_x(l, position + half / 2.0);
  const double lo = map_y(l, s->y[0]), q1 = map_y(l, s->y[1]), median = map_y(l, s->y[2]);
  const double q3 = map_y(l, s->y[3]), hi = map_y(l, s->y[4]);
  const double shade = 1.0 - 0.35;
  const datamunge_plot_RGB dark = {(int)lround(s->color.r * shade), (int)lround(s->color.g * shade),
      (int)lround(s->color.b * shade), s->color.alpha};
  char ink[17];
  css_color(ink, dark);
  svg_line(out, cx, lo, cx, q1, ink, 1.5);
  svg_line(out, cx, q3, cx, hi, ink, 1.5);
  svg_line(out, cap_left, lo, cap_right, lo, ink, 1.5);
  svg_line(out, cap_left, hi, cap_right, hi, ink, 1.5);
  svg_format(out, "  <rect x=\"%g\" y=\"%g\" width=\"%g\" height=\"%g\" fill=\"%s\""
      " fill-opacity=\"0.55\" stroke=\"%s\" stroke-width=\"1.5\"/>\n", left, q3, right - left, q1 - q3, fill, ink);
  svg_line(out, left, median, right, median, ink, 2.5);
  for (size_t i = 5; i < s->ny && !out->failed; ++i)
    svg_format(out, "  <circle cx=\"%g\" cy=\"%g\" r=\"3\" fill=\"none\" stroke=\"%s\""
        " stroke-width=\"1.2\"/>\n", cx, map_y(l, s->y[i]), ink);
}

/** @brief Writes a single scene layer, preserving alpha grouping and draw order. */
static datamunge_status svg_series(Writer* writer, const datamunge_plot_DataSeriesView* s,
    datamunge_plot_RenderLayout l) {
  datamunge_text_buffer* out = &writer->body;
  char color[17];
  css_color(color, s->color);
  const double alpha = opacity(s->color.alpha);
  const bool group_alpha = alpha < 1.0 && s->kind != DATAMUNGE_PLOT_KIND_SCATTER;
  if (group_alpha) svg_format(out, "  <g opacity=\"%g\">\n", alpha);
  switch (s->kind) {
    case DATAMUNGE_PLOT_KIND_LINE:
    case DATAMUNGE_PLOT_KIND_POLYGON:
      if (s->kind == DATAMUNGE_PLOT_KIND_LINE)
        svg_format(out, "  <polyline fill=\"none\" stroke=\"%s\" stroke-width=\"%g\" points=\"",
            color, s->stroke_width);
      else
        SVG_LITERAL(out, "  <polygon points=\"");
      for (size_t i = 0; i < s->nx && !out->failed; ++i)
        append_point(out, map_x(l, s->x[i]), map_y(l, s->y[i]));
      if (s->kind == DATAMUNGE_PLOT_KIND_LINE)
        SVG_LITERAL(out, "\"/>\n");
      else if (s->filled)
        svg_format(out, "\" fill=\"%s\" stroke=\"%s\" stroke-width=\"1\"/>\n", color, color);
      else
        svg_format(out, "\" fill=\"none\" stroke=\"%s\" stroke-width=\"%g\"/>\n", color, s->stroke_width);
      break;
    case DATAMUNGE_PLOT_KIND_SCATTER:
      for (size_t i = 0; i < s->nx && !out->failed; ++i) {
        const datamunge_plot_RGB point = s->n_point_colors ? s->point_colors[i % s->n_point_colors] : s->color;
        svg_marker(out, s->marker_shape, map_x(l, s->x[i]), map_y(l, s->y[i]), s->marker_size, point);
      }
      break;
    case DATAMUNGE_PLOT_KIND_BAR:
      for (size_t i = 0; i < s->nx && !out->failed; ++i) {
        const double left = map_x(l, s->x[i] - s->bar_width / 2.0);
        const double right = map_x(l, s->x[i] + s->bar_width / 2.0);
        const double y0 = map_y(l, 0.0), y1 = map_y(l, s->y[i]);
        svg_format(out, "  <rect x=\"%g\" y=\"%g\" width=\"%g\" height=\"%g\""
            " fill=\"%s\" fill-opacity=\"0.85\"/>\n", left, min_double(y0, y1), right - left, fabs(y1 - y0), color);
      }
      break;
    case DATAMUNGE_PLOT_KIND_BOX:
      svg_box(out, s, l, color);
      break;
    case DATAMUNGE_PLOT_KIND_TEXT:
      if (s->nx) {
        const datamunge_plot_TextAnchor anchor = s->text_hjust < 0.25 ? DATAMUNGE_PLOT_TEXT_START
            : s->text_hjust > 0.75 ? DATAMUNGE_PLOT_TEXT_END : DATAMUNGE_PLOT_TEXT_MIDDLE;
        DATAMUNGE_TRY(svg_text(writer, map_x(l, s->x[0]), map_y(l, s->y[0]) + 0.35 * s->marker_size,
            s->label, s->marker_size, anchor, color, false));
      }
      break;
    case DATAMUNGE_PLOT_KIND_SEGMENT:
      for (size_t i = 1; i < s->nx && !out->failed; i += 2)
        svg_line(out, map_x(l, s->x[i - 1]), map_y(l, s->y[i - 1]), map_x(l, s->x[i]),
            map_y(l, s->y[i]), color, s->stroke_width);
      break;
  }
  if (group_alpha) SVG_LITERAL(out, "  </g>\n");
  return DATAMUNGE_OK;
}

/** @brief True when a layer contributes an automatic legend row. */
static bool legend_series(const datamunge_plot_DataSeriesView* s) {
  return s->label.size && s->kind != DATAMUNGE_PLOT_KIND_TEXT;
}

/** @brief Writes the fitted legend group with manual entries or labelled data layers. */
static datamunge_status svg_legend(Writer* writer, const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout l) {
  datamunge_text_buffer* out = &writer->body;
  SVG_LITERAL(out, "  <g id=\"dm-legend\">\n");
  const bool manual = plot->n_legend != 0;
  const size_t n = manual ? plot->n_legend : plot->n_series;
  size_t rows = 0;
  double widest = 0.0;
  bool markers = false;
  for (size_t i = 0; i < n; ++i) {
    datamunge_text label;
    if (manual) label = plot->legend_labels[i];
    else {
      const datamunge_plot_DataSeriesView* series = &plot->series[i];
      if (!legend_series(series)) continue;
      label = series->label;
      if (series->kind == DATAMUNGE_PLOT_KIND_SCATTER && series->marker_shape != DATAMUNGE_PLOT_MARKER_CIRCLE)
        markers = true;
    }
    widest = max_double(widest, datamunge_plot_detail_text_width(label.data, label.size, 12.0));
    ++rows;
  }
  if (!rows) {
    SVG_LITERAL(out, "  </g>\n");
    return DATAMUNGE_OK;
  }

  const double scale = min_double(1.0, l.plot_w / 64.0);
  const double span = min_double(max_double(140.0 * scale, widest + 38.0 * scale), l.plot_w - 8.0 * scale);
  const double available = max_double(0.0, span - 38.0 * scale);
  const double px = widest > 0.0 ? 12.0 * min_double(1.0, available / widest) : 12.0;
  const double x = l.left + l.plot_w - span;
  const double backing_x = x - 8.0 * scale;
  const double backing_width = span + 2.0 * scale;
  double y = l.top;
  char bg[17], ink[17];
  css_color(bg, plot->settings->background);
  css_color(ink, plot->settings->axis_color);
  svg_format(out, "  <rect x=\"%g\" y=\"%g\" width=\"%g\" height=\"%g\""
      " rx=\"3\" fill=\"%s\" fill-opacity=\"0.85\"/>\n", backing_x, y - 18, backing_width, 20.0 * (double)rows + 6, bg);
  for (size_t i = 0; i < n && !out->failed; ++i) {
    datamunge_text label;
    datamunge_plot_RGB color;
    const datamunge_plot_DataSeriesView* series = manual ? NULL : &plot->series[i];
    if (manual) {
      label = plot->legend_labels[i];
      color = plot->legend_colors[i];
    } else {
      if (!legend_series(series)) continue;
      label = series->label;
      color = series->color;
    }
    if (markers && series->kind == DATAMUNGE_PLOT_KIND_SCATTER) {
      svg_marker(out, series->marker_shape, x + 9.0 * scale, y - 8, 4.5, color);
    } else {
      char css[17];
      css_color(css, color);
      svg_format(out, "  <rect x=\"%g\" y=\"%g\" width=\"%g\" height=\"8\" fill=\"%s\"",
          x, y - 12, 18.0 * scale, css);
      if (manual && color.alpha < 1.0)
        svg_format(out, " fill-opacity=\"%g\"", opacity(color.alpha));
      SVG_LITERAL(out, "/>\n");
    }
    DATAMUNGE_TRY(svg_text(writer, x + 26.0 * scale, y - 4, label, px, DATAMUNGE_PLOT_TEXT_START, ink, false));
    y += 20.0;
  }
  SVG_LITERAL(out, "  </g>\n");
  return DATAMUNGE_OK;
}

/** @brief Emits the native plot body without root wrapper or font definitions. */
static datamunge_status write_body(Writer* writer, const datamunge_plot_PlotView* plot) {
  datamunge_plot_RenderBounds bounds;
  datamunge_plot_RenderLayout layout;
  DATAMUNGE_TRY(datamunge_plot_render_bounds(plot, &bounds));
  DATAMUNGE_TRY(datamunge_plot_compute_layout(plot, bounds, &layout));
  DATAMUNGE_TRY(svg_axes(writer, plot, layout));
  for (size_t i = 0; i < plot->n_ablines && !writer->body.failed; ++i)
    svg_reference(&writer->body, &plot->ablines[i], layout);
  for (size_t i = 0; i < plot->n_series && !writer->body.failed; ++i)
    DATAMUNGE_TRY(svg_series(writer, &plot->series[i], layout));
  return svg_legend(writer, plot, layout);
}

/** @brief Transfers an output buffer or releases it if any append failed. */
static datamunge_status take_text(datamunge_text_buffer* buffer, datamunge_plot_SvgText* out) {
  const size_t size = buffer->size;
  DATAMUNGE_TRY(datamunge_text_take(buffer, &out->data));
  out->size = size;
  return DATAMUNGE_OK;
}

/** @brief Writes the root, shared glyph definitions and completed body into one output buffer. */
static datamunge_status write_document(const Writer* writer, size_t w, size_t h, datamunge_plot_SvgText* out) {
  datamunge_text_buffer document = {0};
  svg_format(&document, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%zu\" height=\"%zu\" viewBox=\"0 0 %zu %zu\">\n",
      w, h, w, h);
  glyph_defs(&document, writer);
  datamunge_text_append(&document, datamunge_text_n(writer->body.data, writer->body.size));
  SVG_LITERAL(&document, "</svg>\n");
  return take_text(&document, out);
}

datamunge_status datamunge_plot_svg(const datamunge_plot_PlotView* plot, bool document, datamunge_plot_SvgText* out) {
  *out = (datamunge_plot_SvgText){0};
  Writer writer = {0};
  datamunge_status status = write_body(&writer, plot);
  if (status == DATAMUNGE_OK) {
    if (writer.body.failed || !document) status = take_text(&writer.body, out);
    else status = write_document(&writer, plot->settings->width, plot->settings->height, out);
  }
  datamunge_text_buffer_free(&writer.body);
  return status;
}

/** @brief Records glyphs from a cached panel body's bounded href attributes. */
static void scan_glyphs(Writer* writer, datamunge_text fragment) {
  const char prefix[] = "href=\"#dm-g-";
  const size_t width = sizeof(prefix) - 1;
  if (fragment.size <= width) return;
  for (size_t i = 0; i < fragment.size - width; ++i) {
    if (fragment.data[i] != 'h' || memcmp(fragment.data + i, prefix, width)) continue;
    size_t pos = i + width;
    size_t glyph = 0;
    while (pos < fragment.size && glyph < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT
        && fragment.data[pos] >= '0' && fragment.data[pos] <= '9') {
      glyph = 10 * glyph + (size_t)(fragment.data[pos] - '0');
      ++pos;
    }
    if (pos > i + width && pos < fragment.size && fragment.data[pos] == '"'
        && glyph < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT)
      mark_glyph(writer, glyph);
    i = pos - 1;
  }
}

datamunge_status datamunge_plot_svg_grid(datamunge_plot_RasterGrid grid, const datamunge_plot_SvgPanel* panels,
    size_t count, datamunge_plot_SvgText* out) {
  *out = (datamunge_plot_SvgText){0};
  if (!grid.rows || !grid.cols || (count && (count - 1) / grid.cols >= grid.rows) || grid.title_band < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid plot SVG grid");
  Writer writer = {0};
  const double band = grid.title.size ? (double)grid.title_band : 0.0;
  const double cell_w = (double)grid.width / (double)grid.cols;
  const double cell_h = ((double)grid.height - band) / (double)grid.rows;
  SVG_LITERAL(&writer.body, "  <rect width=\"100%\" height=\"100%\" fill=\"rgb(255,255,255)\"/>\n");
  datamunge_status status = svg_text(&writer, (double)grid.width / 2.0, band * 0.7, grid.title,
      24.0, DATAMUNGE_PLOT_TEXT_MIDDLE, "rgb(55,65,81)", false);
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < count && !writer.body.failed; ++i) {
      const double x = (double)(i % grid.cols) * cell_w;
      const double y = band + (double)(i / grid.cols) * cell_h;
      const datamunge_plot_SvgPanel panel = panels[i];
      svg_format(&writer.body, "  <svg x=\"%g\" y=\"%g\" width=\"%g\" height=\"%g\""
          " viewBox=\"0 0 %zu %zu\">\n", x, y, cell_w, cell_h, panel.width, panel.height);
      datamunge_text_append(&writer.body, panel.fragment);
      SVG_LITERAL(&writer.body, "  </svg>\n");
      scan_glyphs(&writer, panel.fragment);
    }
    status = writer.body.failed ? take_text(&writer.body, out) : write_document(&writer, grid.width, grid.height, out);
  }
  datamunge_text_buffer_free(&writer.body);
  return status;
}
