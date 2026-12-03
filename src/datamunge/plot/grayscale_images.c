/** @file grayscale_images.c
 *  @brief Fully validated grayscale pixel panels (see grayscale_images.h).
 */
#include <datamunge/plot/grayscale_images.h>

#include <math.h>
#include <stdint.h>

static double value_at(const datamunge_cvec_f64* row, size_t c) { return row->data[(ptrdiff_t)c * row->stride]; }

static datamunge_status draw(const datamunge_plot_GrayscaleImagePanel* panels, size_t count, bool show_values,
                             datamunge_plot_Diagram* d) {
  static const datamunge_plot_RGB white = {255, 255, 255, 1.0}, ink = {15, 23, 42, 1.0};
  datamunge_plot_DiagramStroke stroke = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT, frame = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  double offset = 0;
  stroke.color.r = frame.color.r = 148;
  stroke.color.g = frame.color.g = 163;
  stroke.color.b = frame.color.b = 184;
  stroke.color.alpha = show_values ? 1. : 0.;
  stroke.width = frame.width = .7;
  for (size_t p = 0; p < count; ++p) {
    const datamunge_plot_GrayscaleImagePanel* panel = &panels[p];
    const size_t cols = panel->n_rows == 0 ? 0 : panel->rows[0].size;
    datamunge_plot_DiagramPoint at;
    at.x = offset + (cols ? (double)(cols - 1) / 2 : 0);
    at.y = show_values ? 1.25 : 3.0;
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, panel->title, 20, ink));
    for (size_t r = 0; r < panel->n_rows; ++r)
      for (size_t c = 0; c < cols; ++c) {
        const double value = value_at(&panel->rows[r], c);
        const int gray = (int)lround(value);
        const double x = offset + (double)c, y = -(double)r;
        const datamunge_plot_RGB fill = {gray, gray, gray, 1.0};
        datamunge_plot_DiagramPoint q[4];
        q[0].x = x - .5;
        q[0].y = y - .5;
        q[1].x = x + .5;
        q[1].y = y - .5;
        q[2].x = x + .5;
        q[2].y = y + .5;
        q[3].x = x - .5;
        q[3].y = y + .5;
        DATAMUNGE_TRY(datamunge_plot_Diagram_polygon(d, q, 4, fill, &stroke));
        if (show_values) {
          char text[32];
          const int n = datamunge_text_snprintf(text, sizeof text, "%.4g", value);
          at.x = x;
          at.y = y;
          DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, (datamunge_text){text, (size_t)n}, 14, gray < 128 ? white : ink));
        }
      }
    if (cols && panel->n_rows) {
      /* Thin panel boundary keeps an all-white image's extent visible. */
      const double left = offset - .5, right = offset + (double)cols - .5, top = .5, bottom = .5 - (double)panel->n_rows;
      datamunge_plot_DiagramPoint q[5];
      q[0].x = left;
      q[0].y = top;
      q[1].x = right;
      q[1].y = top;
      q[2].x = right;
      q[2].y = bottom;
      q[3].x = left;
      q[3].y = bottom;
      q[4].x = left;
      q[4].y = top;
      DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, q, 5, &frame));
    }
    offset += (1. < (double)cols ? (double)cols : 1.) + 3;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_diagram_grayscale_images(const datamunge_plot_GrayscaleImagePanel* panels, size_t n,
                                                        bool show_values, size_t max_cells, datamunge_plot_Diagram** out) {
  size_t total = 0, digits = 1;
  double unit;
  datamunge_plot_Diagram* d = NULL;
  datamunge_status st;
  if (n == 0 || n > 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gray images: require one or two panels");
  for (size_t p = 0; p < n; ++p) {
    const datamunge_plot_GrayscaleImagePanel* panel = &panels[p];
    const size_t cols = panel->n_rows == 0 ? 0 : panel->rows[0].size;
    for (size_t r = 0; r < panel->n_rows; ++r) {
      if (panel->rows[r].size != cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gray images: ragged rows");
      for (size_t c = 0; c < cols; ++c) {
        const double value = value_at(&panel->rows[r], c);
        if (!isfinite(value) || value < 0 || value > 255)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gray images: finite0..255 required");
        if (show_values) {
          char text[32];
          const int k = datamunge_text_snprintf(text, sizeof text, "%.4g", value);
          if (k > 0 && digits < (size_t)k) digits = (size_t)k;
        }
      }
    }
    if (cols && panel->n_rows > (SIZE_MAX - total) / cols)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gray images: cell sum overflow");
    total += panel->n_rows * cols;
  }
  if (max_cells && total > max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gray images: complete cell cap");
  if (show_values) {
    const double wide = 14. * (double)digits * .7 + 16;
    unit = 52. < wide ? wide : 52.;
  } else {
    unit = 10.;
  }
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(unit, 1100, &d));
  st = draw(panels, n, show_values, d);
  if (st != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}
