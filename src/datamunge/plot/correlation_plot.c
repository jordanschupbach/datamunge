/** @file correlation_plot.c
 *  @brief Native correlation matrix ordering, glyphs and significance annotations.
 */
#include <datamunge/plot/correlation_plot.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/dendrogram.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdint.h>

/** @brief Reports an unrepresentable correlation matrix or segment array. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "correlation_plot: too many variables");
}

/** @brief Reports failure to allocate correlation chart scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate correlation plot scratch");
}

/** @brief Checks square row views, allowing noncontiguous rows. */
static bool square(const datamunge_cvec_f64* rows, size_t count) {
  if (!rows) return false;
  for (size_t i = 0; i < count; ++i)
    if (rows[i].size != count || !rows[i].data) return false;
  return true;
}

datamunge_status datamunge_plot_correlation_order(const datamunge_cvec_f64* correlations, size_t count,
    bool cluster, size_t* out) {
  if (count && !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_order: missing output");
  if (!cluster || count < 3) {
    for (size_t i = 0; i < count; ++i) out[i] = i;
    return DATAMUNGE_OK;
  }
  if (count > SIZE_MAX / sizeof(double) / count || count > SIZE_MAX / sizeof(datamunge_cvec_f64) ||
      count > SIZE_MAX / sizeof(datamunge_plot_DendrogramMerge)) return too_large();
  if (!square(correlations, count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "average_linkage: distance matrix must be square");
  double* data = datamunge_alloc(count * count * sizeof(*data));
  datamunge_cvec_f64* rows = datamunge_alloc(count * sizeof(*rows));
  datamunge_plot_DendrogramMerge* merges = datamunge_alloc((count - 1) * sizeof(*merges));
  datamunge_status status;
  if (!data || !rows || !merges) status = no_memory();
  else {
    for (size_t i = 0; i < count; ++i) {
      double* row = data + i * count;
      for (size_t j = 0; j < count; ++j) row[j] = i == j ? 0.0 : 1.0 - datamunge_cvec_f64_get(correlations[i], j);
      rows[i] = datamunge_cvec_f64_of(row, count);
    }
    status = datamunge_plot_average_linkage(rows, count, merges);
    if (status == DATAMUNGE_OK) status = datamunge_plot_dendrogram_order(merges, count - 1, out);
  }
  datamunge_free(merges);
  datamunge_free(rows);
  datamunge_free(data);
  return status;
}

/** @brief Draws one square glyph centered on a cell. */
static datamunge_status square_glyph(datamunge_plot_PlotBuilder* plot, double x, double y, double side,
    datamunge_plot_RGB color) {
  const double xx[] = {x-side, x+side, x+side, x-side}, yy[] = {y-side, y-side, y+side, y+side};
  return datamunge_plot_polygon(plot, xx, 4, yy, 4, color, true);
}

/** @brief Draws a circle or Murdoch–Chow ellipse with a fixed 48-point sampling. */
static datamunge_status round_glyph(datamunge_plot_PlotBuilder* plot, double x, double y, double v,
    bool ellipse, datamunge_plot_RGB color) {
  const double phase = ellipse ? acos(v) / 2 : 0;
  const double rad = ellipse ? .45 : .45 * sqrt(fabs(v));
  double xx[48], yy[48];
  for (size_t t = 0; t < 48; ++t) {
    const double angle = 0x1.921fb54442d18p+2 * (double)t / 48;
    xx[t] = x + rad * cos(angle + phase);
    yy[t] = y + rad * (ellipse ? cos(angle - phase) : sin(angle));
  }
  return datamunge_plot_polygon(plot, xx, 48, yy, 48, color, true);
}

/** @brief Renders a correlation glyph with a linearly interpolated diverging color. */
static datamunge_status cell(datamunge_plot_PlotBuilder* plot, double x, double y, double v,
    datamunge_plot_CorrelationGlyph glyph, const datamunge_plot_ColorScale* scale) {
  if (v < -1) v = -1;
  if (v > 1) v = 1;
  datamunge_plot_RGB color;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_color(scale, v, &color));
  switch (glyph) {
    case DATAMUNGE_PLOT_CORRELATION_SQUARE: return square_glyph(plot, x, y, .45 * sqrt(fabs(v)), color);
    case DATAMUNGE_PLOT_CORRELATION_CIRCLE: return round_glyph(plot, x, y, v, false, color);
    case DATAMUNGE_PLOT_CORRELATION_ELLIPSE: return round_glyph(plot, x, y, v, true, color);
    case DATAMUNGE_PLOT_CORRELATION_NUMBER: {
      DATAMUNGE_TRY(square_glyph(plot, x, y, .5, color));
      char number[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      datamunge_plot_format_value(v, 2, number, sizeof(number));
      return datamunge_plot_text(plot, x, y, datamunge_text_of(number), datamunge_plot_contrasting_text(color), 12, .5);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Four coordinate arrays for one segment layer. */
typedef struct Segments {
  double* x0;    /**< Starting x coordinates and backing allocation. */
  double* y0;    /**< Starting y coordinates. */
  double* x1;    /**< Ending x coordinates. */
  double* y1;    /**< Ending y coordinates. */
  size_t length; /**< Used segment count. */
} Segments;

/** @brief Allocates exact space for one segment layer. */
static datamunge_status segment_storage(size_t count, Segments* out) {
  if (count > SIZE_MAX / sizeof(double) / 4) return too_large();
  double* data = datamunge_alloc(4 * count * sizeof(*data));
  if (!data) return no_memory();
  *out = (Segments){data, data + count, data + 2*count, data + 3*count, 0};
  return DATAMUNGE_OK;
}

/** @brief Appends one segment to preallocated storage. */
static void push_segment(Segments* segments, double x0, double y0, double x1, double y1) {
  const size_t i = segments->length++;
  segments->x0[i] = x0;
  segments->y0[i] = y0;
  segments->x1[i] = x1;
  segments->y1[i] = y1;
}

/** @brief Adds a filled segment layer and frees its coordinates. */
static datamunge_status add_segments(datamunge_plot_PlotBuilder* plot, Segments segments,
    datamunge_plot_RGB color, double width) {
  const size_t n = segments.length;
  const datamunge_status status = datamunge_plot_segments(plot, segments.x0, n, segments.y0, n,
      segments.x1, n, segments.y1, n, color, width);
  datamunge_free(segments.x0);
  return status;
}

/** @brief Adds both grid axes in alternating order. */
static datamunge_status grid(datamunge_plot_PlotBuilder* plot, size_t n) {
  if (n >= SIZE_MAX / 2) return too_large();
  Segments segments = {0};
  DATAMUNGE_TRY(segment_storage(2*(n+1), &segments));
  const double end = (double)n - .5;
  for (size_t i = 0; i <= n; ++i) {
    const double t = (double)i - .5;
    push_segment(&segments, t, -.5, t, end);
    push_segment(&segments, -.5, t, end, t);
  }
  return add_segments(plot, segments, (datamunge_plot_RGB){229,231,235,1}, 1.0);
}

/** @brief Marks each visible off-diagonal nonsignificant cell with an ordered pair of lines. */
static datamunge_status crosses(datamunge_plot_PlotBuilder* plot, size_t n, const size_t* order,
    const datamunge_plot_CorrelationPlotOptions* options) {
  if (!options->n_p_rows) return DATAMUNGE_OK;
  size_t lines = 0;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = 0; b < (options->lower_only ? a + 1 : n); ++b)
      if (a != b && datamunge_cvec_f64_get(options->p_values[order[a]], order[b]) > options->alpha) {
        if (lines > SIZE_MAX - 2) return too_large();
        lines += 2;
      }
  if (!lines) return DATAMUNGE_OK;
  Segments segments = {0};
  DATAMUNGE_TRY(segment_storage(lines, &segments));
  for (size_t a = 0; a < n; ++a) {
    const double y = (double)(n - 1 - a);
    for (size_t b = 0; b < (options->lower_only ? a + 1 : n); ++b) {
      if (a == b || !(datamunge_cvec_f64_get(options->p_values[order[a]], order[b]) > options->alpha)) continue;
      const double x = (double)b;
      push_segment(&segments, x-.3, y-.3, x+.3, y+.3);
      push_segment(&segments, x-.3, y+.3, x+.3, y-.3);
    }
  }
  return add_segments(plot, segments, (datamunge_plot_RGB){55,65,81,1}, 1.2);
}

/** @brief Places ordered labels horizontally and the reverse order vertically. */
static datamunge_status ticks(datamunge_plot_PlotBuilder* plot, const datamunge_text* labels, const size_t* order, size_t n) {
  double* positions = datamunge_alloc(n * sizeof(*positions));
  datamunge_text* axis = datamunge_alloc(n * sizeof(*axis));
  datamunge_status status;
  if (!positions || !axis) status = no_memory();
  else {
    for (size_t i = 0; i < n; ++i) {
      positions[i] = (double)i;
      axis[i] = labels[order[i]];
    }
    status = datamunge_plot_x_ticks(plot, positions, n, axis, n);
    if (status == DATAMUNGE_OK) {
      for (size_t i = 0; i < n; ++i) axis[i] = labels[order[n - 1 - i]];
      status = datamunge_plot_y_ticks(plot, positions, n, axis, n);
    }
  }
  datamunge_free(axis);
  datamunge_free(positions);
  return status;
}

/** @brief Renders the coefficient cells and all decorations in the original paint order. */
static datamunge_status draw(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* correlations, size_t n,
    const datamunge_text* labels, const size_t* order, const datamunge_plot_CorrelationPlotOptions* options) {
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE];
  datamunge_plot_ColorScale scale;
  DATAMUNGE_TRY(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette));
  DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(-1, 1, 0, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, &scale));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  settings->show_grid = false;
  for (size_t a = 0; a < n; ++a) {
    const double y = (double)(n - 1 - a);
    for (size_t b = 0; b < (options->lower_only ? a + 1 : n); ++b) {
      const double v = datamunge_cvec_f64_get(correlations[order[a]], order[b]);
      DATAMUNGE_TRY(cell(plot, (double)b, y, v, options->glyph, &scale));
    }
  }
  DATAMUNGE_TRY(grid(plot, n));
  DATAMUNGE_TRY(crosses(plot, n, order, options));
  DATAMUNGE_TRY(ticks(plot, labels, order, n));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.5, (double)n - .5));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -.5, (double)n - .5));
  if (options->color_bar) {
    const double positions[] = {-1, -.5, 0, .5, 1};
    datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
    bar.label = datamunge_text_of("r");
    bar.ticks = positions;
    bar.n_ticks = 5;
    return datamunge_plot_add_color_bar(plot, &scale, &bar);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_correlation_plot(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* correlations, size_t count, const datamunge_text* labels, size_t n_labels,
    const datamunge_plot_CorrelationPlotOptions* options) {
  if (!count || n_labels != count || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_plot: need one label per variable");
  if (count > SIZE_MAX / sizeof(size_t) || count > SIZE_MAX / sizeof(datamunge_text) ||
      count > SIZE_MAX / sizeof(double)) return too_large();
  if (!square(correlations, count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_plot: matrix must be square");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_plot: missing plot");
  const datamunge_plot_CorrelationPlotOptions defaults = {DATAMUNGE_PLOT_CORRELATION_CIRCLE,false,NULL,0,.05,false,true};
  if (!options) options = &defaults;
  if (options->n_p_rows && (options->n_p_rows != count || !square(options->p_values, count)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_plot: p_values must match r");
  size_t* order = datamunge_alloc(count * sizeof(*order));
  if (!order) return no_memory();
  datamunge_status status = datamunge_plot_correlation_order(correlations, count, options->cluster, order);
  if (status == DATAMUNGE_OK) status = draw(plot, correlations, count, labels, order, options);
  datamunge_free(order);
  return status;
}
