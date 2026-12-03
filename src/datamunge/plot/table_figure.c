/** @file table_figure.c
 *  @brief Text widths in the plotting font and table figures (see table_figure.h).
 */
#include <datamunge/plot/table_figure.h>

#include <datamunge/base/alloc.h>

#include "detail/text.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

double datamunge_plot_measure_text(datamunge_text text, double font_size) {
  return datamunge_plot_detail_text_width(text.data, text.size, font_size);
}

datamunge_plot_TableFigureOptions datamunge_plot_TableFigureOptions_default(void) {
  datamunge_plot_TableFigureOptions o;
  o.title.data = NULL;
  o.title.size = 0;
  o.subtitle = o.title;
  o.right_align = NULL;
  o.n_right_align = 0;
  o.font_size = 13;
  o.highlight_rows = NULL;
  o.n_highlight_rows = 0;
  o.max_width = 1300;
  return o;
}

static datamunge_status bad(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }

static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.alpha = 1.0;
  return c;
}

static const double kPad = 14;

/* Column widths at font size f (widest cell plus padding) and their sum. */
static double widths(const datamunge_text* header, size_t cols, const datamunge_text* cells, size_t rows, double f,
                     double* w) {
  for (size_t c = 0; c < cols; ++c) {
    w[c] = datamunge_plot_measure_text(header[c], f);
    for (size_t r = 0; r < rows; ++r) {
      const double m = datamunge_plot_measure_text(cells[r * cols + c], f);
      w[c] = w[c] < m ? m : w[c];
    }
    w[c] += 2 * kPad;
  }
  double total = 0;
  for (size_t c = 0; c < cols; ++c) total += w[c];
  return total;
}

static datamunge_status row_box(datamunge_plot_PlotBuilder* p, double table_h, double row_h, double total, size_t r,
                                datamunge_plot_RGB fill) {
  const double top = table_h - (double)r * row_h, bottom = top - row_h;
  const double x[4] = {0, total, total, 0};
  const double y[4] = {bottom, bottom, top, top};
  return datamunge_plot_polygon(p, x, 4, y, 4, fill, true);
}

static datamunge_status rule(datamunge_plot_PlotBuilder* p, double total, double y, datamunge_plot_RGB color) {
  const double xs[2] = {0, total};
  const double ys[2] = {y, y};
  datamunge_text none;
  none.data = "";
  none.size = 0;
  return datamunge_plot_line(p, xs, 2, ys, 2, none, color, 1.2);
}

static datamunge_status put(datamunge_plot_PlotBuilder* p, const datamunge_plot_TableFigureOptions* o, const double* w,
                            size_t cols, double table_h, double row_h, double font, size_t r,
                            const datamunge_text* cells, datamunge_plot_RGB colour) {
  double x = 0;
  const double y = table_h - ((double)r + 0.5) * row_h;
  for (size_t c = 0; c < cols; ++c) {
    const bool right = c < o->n_right_align && o->right_align[c] != 0;
    DATAMUNGE_TRY(datamunge_plot_text(p, right ? x + w[c] - kPad : x + kPad, y, cells[c], colour, font, right ? 1.0 : 0.0));
    x += w[c];
  }
  return DATAMUNGE_OK;
}

static bool highlighted(const datamunge_plot_TableFigureOptions* o, size_t r) {
  for (size_t i = 0; i < o->n_highlight_rows; ++i)
    if (o->highlight_rows[i] == r) return true;
  return false;
}

static datamunge_status draw(datamunge_plot_PlotBuilder* p, const datamunge_text* header, size_t cols,
                             const datamunge_text* cells, size_t rows, const datamunge_plot_TableFigureOptions* o,
                             double* w) {
  double font = o->font_size;
  double total = widths(header, cols, cells, rows, font, w);
  if (total + 40 > o->max_width) {
    font *= (o->max_width - 40) / (total + 40);
    total = widths(header, cols, cells, rows, font, w);
  }
  const double row_h = 1.9 * font;
  const double n = (double)(rows + 1);
  const double table_h = n * row_h;
  /* Data units are pixels: x from 0 to total, y from 0 (bottom) to table_h (top). */
  const datamunge_plot_RGB band = rgb(241, 245, 249), head = rgb(226, 232, 240), hi = rgb(255, 237, 213),
                           line = rgb(148, 163, 184), ink = rgb(15, 23, 42);
  DATAMUNGE_TRY(row_box(p, table_h, row_h, total, 0, head));
  for (size_t r = 0; r < rows; ++r) {
    if (highlighted(o, r))
      DATAMUNGE_TRY(row_box(p, table_h, row_h, total, r + 1, hi));
    else if (r % 2 == 1)
      DATAMUNGE_TRY(row_box(p, table_h, row_h, total, r + 1, band));
  }
  DATAMUNGE_TRY(rule(p, total, table_h - row_h, line));
  DATAMUNGE_TRY(rule(p, total, 0, line));
  DATAMUNGE_TRY(rule(p, total, table_h, line));
  DATAMUNGE_TRY(put(p, o, w, cols, table_h, row_h, font, 0, header, ink));
  for (size_t r = 0; r < rows; ++r) DATAMUNGE_TRY(put(p, o, w, cols, table_h, row_h, font, r + 1, cells + r * cols, ink));
  const double top_margin = (o->title.size == 0 ? 16.0 : 56.0) + (o->subtitle.size == 0 ? 0.0 : 26.0);
  /* The canvas is wide enough for the title (26 px) and subtitle (16 px) too, up to max_width;
   * a narrower table is centred. Largest of three as std::max({...}): the first largest. */
  double widest = total;
  const double title_w = o->title.size == 0 ? 0.0 : datamunge_plot_measure_text(o->title, 26.0);
  const double subtitle_w = o->subtitle.size == 0 ? 0.0 : datamunge_plot_measure_text(o->subtitle, 16.0);
  if (widest < title_w) widest = title_w;
  if (widest < subtitle_w) widest = subtitle_w;
  const double wanted = widest + 40;
  const double cap = o->max_width < total + 40 ? total + 40 : o->max_width;
  const double canvas = cap < wanted ? cap : wanted;
  const double side = 0.5 * (canvas - total);
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(settings, side, side, top_margin, 16));
  if (o->title.size != 0) DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title));
  if (o->subtitle.size != 0) DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, o->subtitle));
  settings = datamunge_plot_settings(p);
  settings->hide_axes = true;
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, total));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, table_h));
  datamunge_plot_PlotSettings_set_size(settings, (size_t)ceil(canvas), (size_t)ceil(table_h + top_margin + 16));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_table_figure(datamunge_plot_PlotBuilder* p, const datamunge_text* header, size_t cols,
                                            const datamunge_text* cells, const size_t* row_sizes, size_t rows,
                                            const datamunge_plot_TableFigureOptions* o) {
  if (cols == 0) return bad("table_figure: need at least one column");
  if (!(o->font_size > 0)) return bad("table_figure: font size must be positive");
  for (size_t r = 0; r < rows; ++r)
    if (row_sizes[r] != cols) return bad("table_figure: every row needs one cell per column");
  if (cols > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double* w = (double*)datamunge_alloc(cols * sizeof *w);
  if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  const datamunge_status st = draw(p, header, cols, cells, rows, o, w);
  datamunge_free(w);
  return st;
}
