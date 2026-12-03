/** @file heatmap.c
 *  @brief Colour scales, pretty ticks, value labels, annotated heatmaps, colour bars and filled
 *         contours over the plot builder (see heatmap.h).
 */
#include <datamunge/plot/heatmap.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>

#include "../base/platform/int128.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* std::min / std::max as libstdc++ defines their results. */
static double min_d(double a, double b) { return b < a ? b : a; }
static double max_d(double a, double b) { return a < b ? b : a; }

static datamunge_status bad(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void* alloc_n(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.alpha = 1.0;
  return c;
}

static double at(datamunge_cvec_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }

/* ================================================================== colour scales */

datamunge_plot_ColorScale datamunge_plot_ColorScale_default(void) {
  datamunge_plot_ColorScale s;
  s.palette = NULL;
  s.n_palette = 0;
  s.low = 0.0;
  s.high = 1.0;
  s.center = NAN;
  s.missing = rgb(190, 190, 190);
  return s;
}

datamunge_status datamunge_plot_ColorScale_sequential(double low, double high, const datamunge_plot_RGB* palette,
                                                     size_t n_palette, datamunge_plot_ColorScale* out) {
  if (!isfinite(low)) return bad("ColorScale::sequential: low must be finite");
  if (!isfinite(high)) return bad("ColorScale::sequential: high must be finite");
  *out = datamunge_plot_ColorScale_default();
  out->palette = n_palette ? palette : NULL;
  out->n_palette = n_palette;
  out->low = low;
  out->high = high;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_ColorScale_diverging(double low, double high, double center,
                                                    const datamunge_plot_RGB* palette, size_t n_palette,
                                                    datamunge_plot_ColorScale* out) {
  if (!isfinite(low)) return bad("ColorScale::diverging: low must be finite");
  if (!isfinite(high)) return bad("ColorScale::diverging: high must be finite");
  if (!isfinite(center)) return bad("ColorScale::diverging: center must be finite");
  if (center < low || center > high) return bad("ColorScale::diverging: center must lie in [low, high]");
  *out = datamunge_plot_ColorScale_default();
  out->palette = n_palette ? palette : NULL;
  out->n_palette = n_palette;
  out->low = low;
  out->high = high;
  out->center = center;
  return DATAMUNGE_OK;
}

void datamunge_plot_ColorScale_fit_range(const double* values, size_t n, double* low, double* high) {
  double lo = INFINITY, hi = -lo;
  for (size_t i = 0; i < n; ++i) {
    const double v = values[i];
    if (!isfinite(v)) continue;
    lo = min_d(lo, v);
    hi = max_d(hi, v);
  }
  if (!(lo <= hi)) lo = 0.0, hi = 1.0;
  *low = lo;
  *high = hi;
}

double datamunge_plot_ColorScale_fit_diverging_half_width(const double* values, size_t n, double center) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i)
    if (isfinite(values[i])) m = max_d(m, fabs(values[i] - center));
  if (m == 0.0) m = 1.0;
  return m;
}

static double linear_channel(int c) {
  const int clamped = c < 0 ? 0 : (255 < c ? 255 : c);
  const double s = clamped / 255.0;
  return s <= 0.03928 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4);
}

datamunge_plot_RGB datamunge_plot_contrasting_text(datamunge_plot_RGB background) {
  const double lum = 0.2126 * linear_channel(background.r) + 0.7152 * linear_channel(background.g) +
                     0.0722 * linear_channel(background.b);
  /* Contrast with white is 1.05 / (lum + 0.05); with near-black about (lum + 0.05) / 0.06. */
  return (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.0595) ? rgb(255, 255, 255) : rgb(17, 24, 39);
}

/* ================================================================== ticks and labels */

datamunge_status datamunge_plot_pretty_ticks(double low, double high, size_t target, double** out, size_t* n) {
  *out = NULL;
  *n = 0;
  if (!(isfinite(low) && isfinite(high))) return DATAMUNGE_OK;
  if (high < low) {
    const double t = low;
    low = high;
    high = t;
  }
  size_t cap = 8, count = 0;
  double* ticks = (double*)alloc_n(cap, sizeof *ticks);
  if (!ticks) return no_memory();
  if (high == low) {
    ticks[0] = low;
    *out = ticks;
    *n = 1;
    return DATAMUNGE_OK;
  }
  if (target < 1) target = 1;
  static const double kMultipliers[5] = {1.0, 2.0, 2.5, 5.0, 10.0};
  const double raw = (high - low) / (double)target;
  const double mag = pow(10.0, floor(log10(raw)));
  double step = mag;
  for (size_t i = 0; i < 5; ++i) {
    step = kMultipliers[i] * mag;
    if (step >= raw * 0.999) break;
  }
  const double eps = step * 1e-9;
  for (double t = ceil((low - eps) / step) * step; t <= high + eps; t += step) {
    if (count == cap) {
      if (cap > SIZE_MAX / 2 / sizeof *ticks) {
        datamunge_free(ticks);
        return no_memory();
      }
      double* grown = (double*)datamunge_realloc(ticks, 2 * cap * sizeof *ticks);
      if (!grown) {
        datamunge_free(ticks);
        return no_memory();
      }
      ticks = grown;
      cap *= 2;
    }
    ticks[count++] = fabs(t) < eps ? 0.0 : t;
  }
  if (count == 0) {
    datamunge_free(ticks);
    ticks = NULL;
  }
  *out = ticks;
  *n = count;
  return DATAMUNGE_OK;
}

/* "%.*f" of a finite value with 0 <= digits <= 12, computed exactly in integers: the binary
 * value times 10^digits, rounded to nearest with ties to even (as printf and std::format round
 * the exact value). Returns the length written to out, or 0 when the fast path does not apply
 * (no 128-bit integers, an integer above 2^64, a non-finite value), for the printf fallback. */
static size_t fixed_exact(double value, int digits, char* out) {
#if defined(DATAMUNGE_HAVE_U128)
  if (!isfinite(value)) return 0;
  static const uint64_t kPow10[13] = {1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u,
                                      100000000u, 1000000000u, 10000000000u, 100000000000u, 1000000000000u};
  const double a = fabs(value);
  uint64_t integer = 0, fraction = 0;
  if (a != 0.0) {
    int ex = 0;
    const double f = frexp(a, &ex);
    const uint64_t m = (uint64_t)ldexp(f, 53); /* exact: a = m * 2^(ex - 53) */
    const int e = ex - 53;
    if (e >= 0) {
      if (e > 10) return 0; /* m < 2^53, so m << e stays below 2^64 */
      integer = m << e;
    } else {
      const int k = -e;
      const datamunge_u128 p = (datamunge_u128)m * kPow10[digits];
      datamunge_u128 q = 0;
      if (k < 128) {
        q = p >> k;
        const datamunge_u128 r = p - (q << k), half = (datamunge_u128)1 << (k - 1);
        if (r > half || (r == half && (q & 1u))) ++q;
      } /* else p < 2^93 < half: rounds to 0 */
      integer = (uint64_t)(q / kPow10[digits]);
      fraction = (uint64_t)(q % kPow10[digits]);
    }
  }
  char digits_rev[24];
  size_t n = 0, len = 0;
  do {
    digits_rev[n++] = (char)('0' + integer % 10u);
    integer /= 10u;
  } while (integer != 0);
  if (signbit(value)) out[len++] = '-';
  while (n > 0) out[len++] = digits_rev[--n];
  if (digits > 0) {
    out[len++] = '.';
    for (int i = digits - 1; i >= 0; --i) {
      out[len + (size_t)i] = (char)('0' + fraction % 10u);
      fraction /= 10u;
    }
    len += (size_t)digits;
  }
  return len;
#else
  (void)value;
  (void)digits;
  (void)out;
  return 0;
#endif
}

size_t datamunge_plot_format_value(double value, int digits, char* buffer, size_t size) {
  char text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t len;
  if (isnan(value)) {
    memcpy(text, "NA", 3);
    len = 2;
  } else {
    digits = digits < 0 ? 0 : (12 < digits ? 12 : digits);
    len = fixed_exact(value, digits, text);
    if (len == 0) {
      const int written = datamunge_text_snprintf(text, sizeof text, "%.*f", digits, value);
      len = written < 0 ? 0 : ((size_t)written < sizeof text ? (size_t)written : sizeof text - 1);
    }
    text[len] = '\0';
    if (memchr(text, '.', len)) {
      while (len > 0 && text[len - 1] == '0') --len;
      if (len > 0 && text[len - 1] == '.') --len;
      text[len] = '\0';
    }
    if (len == 2 && text[0] == '-' && text[1] == '0') {
      text[0] = '0';
      len = 1;
      text[1] = '\0';
    }
  }
  if (size != 0) {
    const size_t copy = len < size ? len : size - 1;
    memcpy(buffer, text, copy);
    buffer[copy] = '\0';
  }
  return len;
}

void datamunge_plot_data_bounds(datamunge_plot_PlotBuilder* p, double out[4]) {
  double x0 = INFINITY, x1 = -x0, y0 = x0, y1 = -x0;
  const datamunge_plot_PlotSettings* settings = p->vt->settings(p->self);
  /* Fixed limits on both axes replace whatever the layers span: skip reading them. */
  const size_t count = settings->has_x_limits && settings->has_y_limits ? 0 : p->vt->series_count(p->self);
  for (size_t k = 0; k < count; ++k) {
    datamunge_plot_DataSeriesView s;
    p->vt->series_at(p->self, k, &s);
    for (size_t i = 0; i < s.nx; ++i) {
      const double v = s.x[i];
      if (isfinite(v)) x0 = min_d(x0, v), x1 = max_d(x1, v);
    }
    for (size_t i = 0; i < s.ny; ++i) {
      const double v = s.y[i];
      if (isfinite(v)) y0 = min_d(y0, v), y1 = max_d(y1, v);
    }
  }
  if (settings->has_x_limits) x0 = settings->x_min, x1 = settings->x_max;
  if (settings->has_y_limits) y0 = settings->y_min, y1 = settings->y_max;
  if (!(x0 <= x1)) x0 = x1 = NAN;
  if (!(y0 <= y1)) y0 = y1 = NAN;
  out[0] = x0;
  out[1] = x1;
  out[2] = y0;
  out[3] = y1;
}

/* ================================================================== colour bar */

/* Approximate rendered width of text in pixels: 0.6 em per character (UTF-8 continuation bytes
 * are not counted). */
static double text_width_px(datamunge_text text, double font_size) {
  size_t chars = 0;
  for (size_t i = 0; i < text.size; ++i) chars += ((unsigned char)text.data[i] & 0xC0) != 0x80;
  return 0.6 * font_size * (double)chars;
}

/* Plot-area width in pixels after the default or custom horizontal margins (at least 100). */
static double plot_area_px(const datamunge_plot_PlotSettings* s) {
  const double margins = s->has_margins ? s->margin_left + s->margin_right : 114.0;
  return max_d(100.0, (double)s->width - margins);
}

static datamunge_text text_of(const char* s, size_t n) {
  datamunge_text t;
  t.data = s;
  t.size = n;
  return t;
}

datamunge_plot_ColorBarOptions datamunge_plot_ColorBarOptions_default(void) {
  datamunge_plot_ColorBarOptions o;
  o.label = text_of(NULL, 0);
  o.ticks = NULL;
  o.n_ticks = 0;
  o.digits = 2;
  o.steps = 64;
  o.width_fraction = 0.045;
  o.gap_fraction = 0.04;
  o.font_size = 11.0;
  return o;
}

static datamunge_status quad(datamunge_plot_PlotBuilder* p, double left, double right, double bottom, double top,
                             datamunge_plot_RGB color, bool filled) {
  const double x[4] = {left, right, right, left};
  const double y[4] = {bottom, bottom, top, top};
  return datamunge_plot_polygon(p, x, 4, y, 4, color, filled);
}

static datamunge_status color_bar_body(datamunge_plot_PlotBuilder* p, const datamunge_plot_ColorScale* scale,
                                       const datamunge_plot_ColorBarOptions* o, const double* b, const double* ticks,
                                       size_t nticks) {
  const double span = b[1] > b[0] ? b[1] - b[0] : 1.0;
  const double y_lo = b[2], y_hi = b[3] > b[2] ? b[3] : b[2] + 1.0;
  char label[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];

  double label_px = 0.0;
  for (size_t i = 0; i < nticks; ++i) {
    const size_t len = datamunge_plot_format_value(ticks[i], o->digits, label, sizeof label);
    label_px = max_d(label_px, text_width_px(text_of(label, len), o->font_size));
  }
  label_px += 22.0;
  label_px = max_d(label_px, text_width_px(o->label, o->font_size) * 0.5 + 4.0);
  const double base = span * (1.0 + o->gap_fraction + o->width_fraction);
  const double avail = plot_area_px(datamunge_plot_settings(p));
  const double total = base / max_d(0.2, 1.0 - label_px / avail);
  const double left = b[0] + span * (1.0 + o->gap_fraction);
  const double right = left + span * o->width_fraction;
  const double unit = total / avail; /* data units per pixel */
  const double bar_lo = y_lo, bar_hi = y_hi - (o->label.size == 0 ? 0.0 : (y_hi - y_lo) * 0.08);

  const double dy = (bar_hi - bar_lo) / (double)o->steps;
  for (size_t k = 0; k < o->steps; ++k) {
    const double t = ((double)k + 0.5) / (double)o->steps;
    const double bot = bar_lo + dy * (double)k;
    const double top = min_d(bar_hi, bot + dy * 1.15);
    datamunge_plot_RGB color;
    DATAMUNGE_TRY(datamunge_plot_ColorScale_color(scale, datamunge_plot_ColorScale_value_at(scale, t), &color));
    DATAMUNGE_TRY(quad(p, left, right, bot, top, color, true));
  }
  const datamunge_plot_RGB ink = rgb(55, 65, 81);
  DATAMUNGE_TRY(quad(p, left, right, bar_lo, bar_hi, ink, false));
  for (size_t i = 0; i < nticks; ++i) {
    const double pos = datamunge_plot_ColorScale_position(scale, ticks[i]);
    if (isnan(pos)) continue;
    const double y = bar_lo + pos * (bar_hi - bar_lo);
    const size_t len = datamunge_plot_format_value(ticks[i], o->digits, label, sizeof label);
    const double x0 = right, x1 = right + 5 * unit;
    DATAMUNGE_TRY(datamunge_plot_segments(p, &x0, 1, &y, 1, &x1, 1, &y, 1, ink, 1.0));
    DATAMUNGE_TRY(datamunge_plot_text(p, right + (8.0 + text_width_px(text_of(label, len), o->font_size) / 2.0) * unit,
                                      y, text_of(label, len), ink, o->font_size, 0.5));
  }
  if (o->label.size != 0) {
    DATAMUNGE_TRY(datamunge_plot_text(p, (left + right) / 2.0 + text_width_px(o->label, o->font_size) * 0.25 * unit,
                                      y_hi - (y_hi - y_lo) * 0.03, o->label, rgb(31, 41, 55), o->font_size, 0.5));
  }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, b[0], b[0] + total));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, y_lo, y_hi));
  settings->show_grid = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_color_bar(datamunge_plot_PlotBuilder* p, const datamunge_plot_ColorScale* scale,
                                             const datamunge_plot_ColorBarOptions* options) {
  if (options->steps == 0) return bad("add_color_bar: steps must be positive");
  double b[4];
  datamunge_plot_data_bounds(p, b);
  if (isnan(b[0]) || isnan(b[2])) return bad("add_color_bar: plot has no data or limits");
  if (options->n_ticks != 0) return color_bar_body(p, scale, options, b, options->ticks, options->n_ticks);
  double* ticks = NULL;
  size_t nticks = 0;
  DATAMUNGE_TRY(datamunge_plot_pretty_ticks(scale->low, scale->high, 5, &ticks, &nticks));
  const datamunge_status st = color_bar_body(p, scale, options, b, ticks, nticks);
  datamunge_free(ticks);
  return st;
}

/* ================================================================== heatmap */

datamunge_plot_HeatmapOptions datamunge_plot_HeatmapOptions_default(void) {
  datamunge_plot_HeatmapOptions o;
  memset(&o, 0, sizeof o);
  o.row_labels = NULL;
  o.col_labels = NULL;
  o.has_scale = false;
  o.scale = datamunge_plot_ColorScale_default();
  o.diverging = false;
  o.center = 0.0;
  o.show_values = false;
  o.digits = 2;
  o.cell_text = NULL;
  o.cell_text_row_sizes = NULL;
  o.cell_text_rows = 0;
  o.font_size = 13.0;
  o.color_bar = true;
  o.color_bar_label = text_of(NULL, 0);
  o.cell_border = rgb(255, 255, 255);
  return o;
}

/* The heatmap's colour scale: the given one, or one fitted to the finite values with a default
 * palette written to pal (room for DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE colours). */
static datamunge_status heatmap_scale(const datamunge_cvec_f64* values, size_t rows, size_t cols,
                                      const datamunge_plot_HeatmapOptions* o, datamunge_plot_RGB* pal,
                                      datamunge_plot_ColorScale* out) {
  if (o->has_scale) {
    *out = o->scale;
    return DATAMUNGE_OK;
  }
  if (rows > SIZE_MAX / cols) return no_memory();
  double* flat = (double*)alloc_n(rows * cols, sizeof *flat);
  if (!flat) return no_memory();
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) flat[i * cols + j] = at(values[i], j);
  datamunge_status st;
  if (o->diverging) {
    const double m = datamunge_plot_ColorScale_fit_diverging_half_width(flat, rows * cols, o->center);
    datamunge_free(flat);
    st = datamunge_plot_ColorScale_diverging(o->center - m, o->center + m, o->center, NULL, 0, out);
    if (st == DATAMUNGE_OK) st = datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, pal);
    out->palette = pal;
    out->n_palette = DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE;
  } else {
    double lo, hi;
    datamunge_plot_ColorScale_fit_range(flat, rows * cols, &lo, &hi);
    datamunge_free(flat);
    st = datamunge_plot_ColorScale_sequential(lo, hi, NULL, 0, out);
    if (st == DATAMUNGE_OK) st = datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, pal);
    out->palette = pal;
    out->n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  }
  return st;
}

static datamunge_status heatmap_borders(datamunge_plot_PlotBuilder* p, size_t rows, size_t cols,
                                        datamunge_plot_RGB color) {
  const size_t n = (cols - 1) + (rows - 1);
  if (n == 0) return DATAMUNGE_OK;
  double* buf = (double*)alloc_n(n, 4 * sizeof *buf);
  if (!buf) return no_memory();
  double *x0 = buf, *y0 = buf + n, *x1 = buf + 2 * n, *y1 = buf + 3 * n;
  size_t k = 0;
  for (size_t j = 1; j < cols; ++j, ++k) {
    const double x = (double)j - 0.5;
    x0[k] = x, y0[k] = -0.5, x1[k] = x, y1[k] = (double)rows - 0.5;
  }
  for (size_t i = 1; i < rows; ++i, ++k) {
    const double y = (double)i - 0.5;
    x0[k] = -0.5, y0[k] = y, x1[k] = (double)cols - 0.5, y1[k] = y;
  }
  const datamunge_status st = datamunge_plot_segments(p, x0, n, y0, n, x1, n, y1, n, color, 1.0);
  datamunge_free(buf);
  return st;
}

static datamunge_status heatmap_ticks(datamunge_plot_PlotBuilder* p, size_t rows, size_t cols,
                                      const datamunge_plot_HeatmapOptions* o) {
  datamunge_status st = DATAMUNGE_OK;
  if (o->n_col_labels != 0) {
    double* pos = (double*)alloc_n(cols, sizeof *pos);
    if (!pos) return no_memory();
    for (size_t j = 0; j < cols; ++j) pos[j] = (double)j;
    st = datamunge_plot_x_ticks(p, pos, cols, o->col_labels, o->n_col_labels);
    datamunge_free(pos);
    if (st != DATAMUNGE_OK) return st;
  }
  if (o->n_row_labels != 0) {
    double* pos = (double*)alloc_n(rows, sizeof *pos);
    datamunge_text* labels = (datamunge_text*)alloc_n(rows, sizeof *labels);
    if (!pos || !labels) {
      datamunge_free(pos);
      datamunge_free(labels);
      return no_memory();
    }
    for (size_t i = 0; i < rows; ++i) {
      pos[i] = (double)i;
      labels[i] = o->row_labels[rows - 1 - i];
    }
    st = datamunge_plot_y_ticks(p, pos, rows, labels, rows);
    datamunge_free(pos);
    datamunge_free(labels);
  }
  return st;
}

datamunge_status datamunge_plot_add_heatmap(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* values,
                                           size_t rows, const datamunge_plot_HeatmapOptions* o) {
  if (rows == 0 || values[0].size == 0) return bad("add_heatmap: matrix is empty");
  const size_t cols = values[0].size;
  for (size_t i = 0; i < rows; ++i)
    if (values[i].size != cols) return bad("add_heatmap: matrix rows differ in length");
  if (o->n_row_labels != 0 && o->n_row_labels != rows) return bad("add_heatmap: need one row label per row");
  if (o->n_col_labels != 0 && o->n_col_labels != cols) return bad("add_heatmap: need one column label per column");
  if (o->cell_text_rows != 0) {
    if (o->cell_text_rows != rows) return bad("add_heatmap: cell_text must match the matrix");
    for (size_t i = 0; i < rows; ++i)
      if (o->cell_text_row_sizes[i] != cols) return bad("add_heatmap: cell_text must match the matrix");
  }
  datamunge_plot_RGB* pal = NULL;
  if (!o->has_scale) {
    pal = (datamunge_plot_RGB*)alloc_n(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, sizeof *pal);
    if (!pal) return no_memory();
  }
  datamunge_plot_ColorScale scale;
  datamunge_status st = heatmap_scale(values, rows, cols, o, pal, &scale);
  const bool borders = o->cell_border.alpha > 0.0;
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  /* Capacity hint: one layer per cell, one per cell text, the borders. */
  if (st == DATAMUNGE_OK && p->vt->reserve_series && rows <= SIZE_MAX / 2 / cols) {
    const bool texts = o->cell_text_rows != 0 || o->show_values;
    p->vt->reserve_series(p->self, rows * cols * (texts ? 2u : 1u) + 1u);
  }
  for (size_t i = 0; i < rows && st == DATAMUNGE_OK; ++i) {
    const double yc = (double)(rows - 1 - i);
    for (size_t j = 0; j < cols && st == DATAMUNGE_OK; ++j) {
      const double xc = (double)j;
      const double v = at(values[i], j);
      datamunge_plot_RGB c;
      st = datamunge_plot_ColorScale_color(&scale, v, &c);
      if (st == DATAMUNGE_OK) st = quad(p, xc - 0.5, xc + 0.5, yc - 0.5, yc + 0.5, c, true);
      if (st != DATAMUNGE_OK) break;
      datamunge_text text = text_of(NULL, 0);
      if (o->cell_text_rows != 0)
        text = o->cell_text[i * cols + j];
      else if (o->show_values && !isnan(v))
        text = text_of(buf, datamunge_plot_format_value(v, o->digits, buf, sizeof buf));
      if (text.size != 0)
        st = datamunge_plot_text(p, xc, yc, text, datamunge_plot_contrasting_text(c), o->font_size, 0.5);
    }
  }
  if (st == DATAMUNGE_OK && borders) st = heatmap_borders(p, rows, cols, o->cell_border);
  if (st == DATAMUNGE_OK) {
    datamunge_plot_settings(p)->show_grid = false;
    st = heatmap_ticks(p, rows, cols, o);
  }
  if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.5, (double)cols - 0.5);
  if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.5, (double)rows - 0.5);
  if (st == DATAMUNGE_OK && o->color_bar) {
    datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
    bar.label = o->color_bar_label;
    st = datamunge_plot_add_color_bar(p, &scale, &bar);
  }
  datamunge_free(pal);
  return st;
}

datamunge_status datamunge_plot_heatmap(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* values, size_t rows,
                                       const datamunge_plot_HeatmapOptions* options) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, text_of("", 0)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, text_of("", 0)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, text_of("", 0)));
  return datamunge_plot_add_heatmap(p, values, rows, options);
}

/* ================================================================== filled contours */

/* Number of leading elements not greater than value: the classic binary search with the
 * comparison value < a[middle] (std::upper_bound's contract; on sorted input the result is
 * unique). */
static size_t upper_bound_d(const double* a, size_t n, double value) {
  size_t first = 0, len = n;
  while (len > 0) {
    const size_t half = len >> 1;
    const size_t middle = first + half;
    if (value < a[middle]) {
      len = half;
    } else {
      first = middle + 1;
      len = len - half - 1;
    }
  }
  return first;
}

static size_t band_of(const double* levels, size_t n, double value) {
  const size_t it = upper_bound_d(levels, n, value);
  const size_t k = it == 0 ? 0 : it - 1;
  return n - 2 < k ? n - 2 : k;
}

datamunge_status datamunge_plot_contour_band(const double* levels, size_t n, double value, size_t* out) {
  if (n < 2) return bad("contour_band: need at least two levels");
  *out = band_of(levels, n, value);
  return DATAMUNGE_OK;
}

datamunge_plot_FilledContourOptions datamunge_plot_FilledContourOptions_default(void) {
  datamunge_plot_FilledContourOptions o;
  memset(&o, 0, sizeof o);
  o.levels = NULL;
  o.n_levels = 0;
  o.has_scale = false;
  o.scale = datamunge_plot_ColorScale_default();
  o.draw_lines = true;
  o.line_color = rgb(55, 65, 81);
  o.line_color.alpha = 0.6;
  o.line_width = 0.8;
  o.color_bar = false;
  o.color_bar_label = text_of(NULL, 0);
  return o;
}

/* Bilinear value at a point inside the grid; NaN if any corner is NaN. */
static double bilinear(const double* x, size_t nx, const double* y, size_t ny, const datamunge_cvec_f64* z, double px,
                       double py) {
  size_t ix = upper_bound_d(x, nx, px), iy = upper_bound_d(y, ny, py);
  if (nx - 1 < ix) ix = nx - 1;
  if (ny - 1 < iy) iy = ny - 1;
  const size_t i1 = ix < 1 ? 1 : ix, j1 = iy < 1 ? 1 : iy;
  const double tx = (px - x[i1 - 1]) / (x[i1] - x[i1 - 1]), ty = (py - y[j1 - 1]) / (y[j1] - y[j1 - 1]);
  return (1 - tx) * (1 - ty) * at(z[i1 - 1], j1 - 1) + tx * (1 - ty) * at(z[i1], j1 - 1) +
         (1 - tx) * ty * at(z[i1 - 1], j1) + tx * ty * at(z[i1], j1);
}

static datamunge_status contour_lines(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                      size_t ny, const datamunge_cvec_f64* z, const double* levels, size_t nlevels,
                                      const datamunge_plot_FilledContourOptions* o) {
  /* RPlot::contour() takes rows of y holding x samples: transpose. */
  if (ny > SIZE_MAX / nx) return no_memory();
  double* zt = (double*)alloc_n(nx * ny, sizeof *zt);
  datamunge_cvec_f64* rows = (datamunge_cvec_f64*)alloc_n(ny, sizeof *rows);
  if (!zt || !rows) {
    datamunge_free(zt);
    datamunge_free(rows);
    return no_memory();
  }
  for (size_t i = 0; i < nx; ++i)
    for (size_t j = 0; j < ny; ++j) zt[j * nx + i] = at(z[i], j);
  for (size_t j = 0; j < ny; ++j) rows[j] = datamunge_cvec_f64_of(zt + j * nx, nx);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 1; k + 1 < nlevels && st == DATAMUNGE_OK; ++k)
    st = datamunge_plot_contour(p, x, nx, y, ny, rows, ny, levels[k], o->line_color, o->line_width);
  datamunge_free(zt);
  datamunge_free(rows);
  return st;
}

static datamunge_status filled_body(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                    size_t ny, const datamunge_cvec_f64* z, const double* levels, size_t nlevels,
                                    const datamunge_plot_FilledContourOptions* o, datamunge_plot_RGB* pal) {
  for (size_t k = 1; k < nlevels; ++k)
    if (!(levels[k] > levels[k - 1])) return bad("add_filled_contours: levels must increase");
  datamunge_plot_ColorScale scale;
  if (o->has_scale) {
    scale = o->scale;
  } else {
    DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(levels[0], levels[nlevels - 1], NULL, 0, &scale));
    DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, pal));
    scale.palette = pal;
    scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  }
  datamunge_plot_RGB* fills = (datamunge_plot_RGB*)alloc_n(nlevels - 1, sizeof *fills);
  if (!fills) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k + 1 < nlevels && st == DATAMUNGE_OK; ++k)
    st = datamunge_plot_ColorScale_color(&scale, 0.5 * (levels[k] + levels[k + 1]), &fills[k]);

  const size_t ncx = (nx - 1) * 4, ncy = (ny - 1) * 4;
  const double x_lo = x[0], x_hi = x[nx - 1], y_lo = y[0], y_hi = y[ny - 1];
  const double dx = (x_hi - x_lo) / (double)ncx, dy = (y_hi - y_lo) / (double)ncy;
  for (size_t gy = 0; gy < ncy && st == DATAMUNGE_OK; ++gy) {
    const double py = y_lo + ((double)gy + 0.5) * dy;
    size_t run_start = 0, run_band = SIZE_MAX;
    for (size_t gx = 0; gx <= ncx; ++gx) {
      size_t band = SIZE_MAX;
      if (gx < ncx) {
        const double v = bilinear(x, nx, y, ny, z, x_lo + ((double)gx + 0.5) * dx, py);
        if (!isnan(v)) band = band_of(levels, nlevels, v);
      }
      if (band == run_band) continue;
      if (run_band != SIZE_MAX) {
        const double left = x_lo + (double)run_start * dx;
        const double right = min_d(x_hi, x_lo + ((double)gx + 0.25) * dx);
        const double bottom = y_lo + (double)gy * dy, top = min_d(y_hi, bottom + 1.25 * dy);
        st = quad(p, left, right, bottom, top, fills[run_band], true);
        if (st != DATAMUNGE_OK) break;
      }
      run_start = gx;
      run_band = band;
    }
  }
  datamunge_free(fills);
  if (st == DATAMUNGE_OK && o->draw_lines && nlevels > 2) st = contour_lines(p, x, nx, y, ny, z, levels, nlevels, o);
  if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), x_lo, x_hi);
  if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), y_lo, y_hi);
  if (st == DATAMUNGE_OK && o->color_bar) {
    datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
    bar.label = o->color_bar_label;
    bar.ticks = levels;
    bar.n_ticks = nlevels;
    st = datamunge_plot_add_color_bar(p, &scale, &bar);
  }
  return st;
}

datamunge_status datamunge_plot_add_filled_contours(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                   const double* y, size_t ny, const datamunge_cvec_f64* z, size_t nz,
                                                   const datamunge_plot_FilledContourOptions* o) {
  if (nx < 2 || ny < 2 || nz != nx)
    return bad("add_filled_contours: need at least 2 x and y values and one row of z per x");
  for (size_t i = 0; i < nz; ++i)
    if (z[i].size != ny) return bad("add_filled_contours: each row of z needs one value per y");
  for (size_t i = 1; i < nx; ++i)
    if (!(x[i] > x[i - 1])) return bad("add_filled_contours: x must increase");
  for (size_t j = 1; j < ny; ++j)
    if (!(y[j] > y[j - 1])) return bad("add_filled_contours: y must increase");
  double* flat = (double*)alloc_n(nx * ny, sizeof *flat);
  if (!flat) return no_memory();
  for (size_t i = 0; i < nz; ++i)
    for (size_t j = 0; j < ny; ++j) flat[i * ny + j] = at(z[i], j);
  double fit_lo, fit_hi;
  datamunge_plot_ColorScale_fit_range(flat, nx * ny, &fit_lo, &fit_hi);
  datamunge_free(flat);

  double* owned = NULL;
  const double* levels = o->levels;
  size_t nlevels = o->n_levels;
  double pair[2];
  if (nlevels == 0) {
    DATAMUNGE_TRY(datamunge_plot_pretty_ticks(fit_lo, fit_hi, 8, &owned, &nlevels));
    levels = owned;
  }
  if (nlevels < 2) {
    pair[0] = fit_lo;
    pair[1] = fit_hi > fit_lo ? fit_hi : fit_lo + 1.0;
    levels = pair;
    nlevels = 2;
  }
  datamunge_plot_RGB* pal = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!o->has_scale) {
    pal = (datamunge_plot_RGB*)alloc_n(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, sizeof *pal);
    if (!pal) st = no_memory();
  }
  if (st == DATAMUNGE_OK) st = filled_body(p, x, nx, y, ny, z, levels, nlevels, o, pal);
  datamunge_free(pal);
  datamunge_free(owned);
  return st;
}
