/** @file membership_plots.c
 *  @brief Shaded membership scatter and stacked membership bars (C port of
 *         membership_plots.cpp).
 */
#include <datamunge/stats/membership_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

/** @brief Room for "cluster <size_t>" or "largest membership < <value>". */
#define NAME_SIZE (DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 32)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "membership plots: out of memory"); }

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status set_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                  ...) {
  datamunge_text_buffer b = {0};
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (b.failed) {
    datamunge_text_buffer_free(&b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b.data ? b.data : "", b.size));
  datamunge_text_buffer_free(&b);
  return st;
}

static datamunge_status check_row(datamunge_cvec_f64 u) {
  double s = 0;
  size_t k;
  if (u.size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "membership: empty row");
  for (k = 0; k < u.size; ++k) {
    const double v = datamunge_cvec_f64_get(u, k);
    if (!(v >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "membership: values must be nonnegative");
    s += v;
  }
  if (fabs(s - 1) > 1e-6) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "membership: each row must sum to one");
  return DATAMUNGE_OK;
}

/** @brief Index of the first largest value (std::max_element) of a nonempty row. */
static size_t argmax(datamunge_cvec_f64 u) {
  size_t k, best = 0;
  for (k = 1; k < u.size; ++k)
    if (datamunge_cvec_f64_get(u, best) < datamunge_cvec_f64_get(u, k)) best = k;
  return best;
}

static datamunge_plot_RGB mix(datamunge_cvec_f64 u) {
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  double r = 0, g = 0, b = 0;
  size_t k;
  datamunge_plot_RGB out;
  for (k = 0; k < u.size; ++k) {
    const datamunge_plot_RGB c = pal[k % np];
    const double w = datamunge_cvec_f64_get(u, k);
    r += w * c.r, g += w * c.g, b += w * c.b;
  }
  out.r = (unsigned char)lround(r);
  out.g = (unsigned char)lround(g);
  out.b = (unsigned char)lround(b);
  out.alpha = 1.0;
  return out;
}

datamunge_status datamunge_stats_membership_color(const double* u, size_t k, datamunge_plot_RGB* out) {
  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(u, k);
  DATAMUNGE_TRY(check_row(row));
  *out = mix(row);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_membership_points(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                       const double* y, size_t ny, const datamunge_cvec_f64* U,
                                                       size_t nu, const double* cx, size_t ncx, const double* cy,
                                                       size_t ncy, double crisp, datamunge_text x_label,
                                                       datamunge_text y_label) {
  static const datamunge_plot_RGB ink = {17, 24, 39, 1.0}, orange = {234, 88, 12, 1.0};
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  double *rx = NULL, *ry = NULL;
  char* names = NULL;
  datamunge_text* labels = NULL;
  datamunge_plot_RGB* cols = NULL;
  size_t nr = 0, i, c, nn = 0;
  char crisp_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], ring[NAME_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  if (ny != nx || nu != nx)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_membership_points: x, y and membership must match");
  if (ncx != ncy) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_membership_points: centre coordinates must match");
  datamunge_plot_format_value(crisp, 3, crisp_text, sizeof crisp_text);
  datamunge_text_snprintf(ring, sizeof ring, "largest membership < %s", crisp_text);
  c = nu ? U[0].size : 0;
  if (nx > SIZE_MAX / sizeof(double) / 2 || c > SIZE_MAX / NAME_SIZE - 2 ||
      c + 2 > SIZE_MAX / (sizeof(datamunge_text) + sizeof(datamunge_plot_RGB)))
    return no_memory();
  rx = (double*)datamunge_alloc((2 * nx + 1) * sizeof(double));
  names = (char*)datamunge_alloc((c + 1) * NAME_SIZE);
  labels = (datamunge_text*)datamunge_alloc((c + 2) * sizeof(datamunge_text));
  cols = (datamunge_plot_RGB*)datamunge_alloc((c + 2) * sizeof(datamunge_plot_RGB));
  if (!rx || !names || !labels || !cols) {
    st = no_memory();
    goto done;
  }
  ry = rx + nx;
  for (i = 0; i < nx; ++i) {
    TRY_GOTO(check_row(U[i]));
    if (datamunge_cvec_f64_get(U[i], argmax(U[i])) < crisp) rx[nr] = x[i], ry[nr] = y[i], ++nr;
  }
  if (nr) TRY_GOTO(datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_of(ring), ink, 8.0));
  for (i = 0; i < nx; ++i) {
    const datamunge_plot_RGB color = mix(U[i]); /* rows were checked above */
    TRY_GOTO(datamunge_plot_points(p, &x[i], 1, &y[i], 1, datamunge_text_of(""), color, 5.0));
  }
  /* Legend swatches for the pure cluster colours. */
  for (i = 0; i < c; ++i) {
    char* name = names + i * NAME_SIZE;
    datamunge_text_snprintf(name, NAME_SIZE, "cluster %zu", i + 1);
    labels[nn] = datamunge_text_of(name), cols[nn] = pal[i % np], ++nn;
  }
  if (ncx) {
    TRY_GOTO(datamunge_plot_points(p, cx, ncx, cy, ncy, datamunge_text_of("centres"), orange, 11.0));
    labels[nn] = datamunge_text_of("centres"), cols[nn] = orange, ++nn;
  }
  if (nr) labels[nn] = datamunge_text_of(ring), cols[nn] = ink, ++nn;
  TRY_GOTO(datamunge_plot_legend(p, labels, nn, cols, nn));
  /* Headroom above the data for the legend, which is drawn at the top right. */
  if (nx) {
    double ylo = y[0], yhi = y[0], span;
    for (i = 1; i < nx; ++i) {
      if (y[i] < ylo) ylo = y[i];
      if (!(y[i] < yhi)) yhi = y[i];
    }
    span = yhi > ylo ? yhi - ylo : 1.0;
    TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ylo - 0.05 * span,
                                                      yhi + (0.12 + 0.07 * (double)nn) * span));
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Fuzzy memberships")));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%zu points; %zu with largest membership below %s", nx, nr,
                     crisp_text));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_label));
done:
  datamunge_free(rx);
  datamunge_free(names);
  datamunge_free(labels);
  datamunge_free(cols);
  return st;
}

datamunge_status datamunge_stats_plot_membership_bars(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* U,
                                                     size_t n) {
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  size_t c, i, k, q, width, *order = NULL, *tmp = NULL, *arg = NULL;
  double *top = NULL, *pos = NULL, *values = NULL, *sum = NULL, *cnt = NULL;
  datamunge_cvec_f64* rows = NULL;
  char* names = NULL;
  datamunge_text* labels = NULL;
  datamunge_plot_RGB* cols = NULL;
  datamunge_text_buffer means = {0};
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_membership_bars: no rows");
  c = U[0].size;
  for (i = 0; i < n; ++i) {
    if (U[i].size != c) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_membership_bars: rows must have equal length");
    DATAMUNGE_TRY(check_row(U[i]));
  }
  /* c >= 1 here (check_row rejects empty rows). */
  if (n > SIZE_MAX / sizeof(double) / 4 || c > SIZE_MAX / NAME_SIZE || (n > 0 && c > SIZE_MAX / sizeof(double) / n))
    return no_memory();
  order = (size_t*)datamunge_alloc(3 * n * sizeof(size_t));
  top = (double*)datamunge_alloc(2 * n * sizeof(double));
  values = (double*)datamunge_alloc(c * n * sizeof(double));
  sum = (double*)datamunge_alloc(2 * c * sizeof(double));
  rows = (datamunge_cvec_f64*)datamunge_alloc(c * sizeof(datamunge_cvec_f64));
  names = (char*)datamunge_alloc(c * NAME_SIZE);
  labels = (datamunge_text*)datamunge_alloc(c * sizeof(datamunge_text));
  cols = (datamunge_plot_RGB*)datamunge_alloc(c * sizeof(datamunge_plot_RGB));
  if (!order || !top || !values || !sum || !rows || !names || !labels || !cols) {
    st = no_memory();
    goto done;
  }
  tmp = order + n, arg = tmp + n, pos = top + n, cnt = sum + c;
  for (i = 0; i < n; ++i) {
    order[i] = i, arg[i] = argmax(U[i]), top[i] = datamunge_cvec_f64_get(U[i], arg[i]);
    pos[i] = (double)i;
  }
  /* Stable merge sort: by hard cluster, then decreasing largest membership. */
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, o = i;
      while (l < mid && r < end) {
        const size_t a = order[r], b = order[l];
        const int less = arg[a] != arg[b] ? arg[a] < arg[b] : top[a] > top[b];
        tmp[o++] = less ? order[r++] : order[l++];
      }
      while (l < mid) tmp[o++] = order[l++];
      while (r < end) tmp[o++] = order[r++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
  for (q = 0; q < n; ++q)
    for (k = 0; k < c; ++k) values[k * n + q] = datamunge_cvec_f64_get(U[order[q]], k);
  for (k = 0; k < c; ++k) {
    char* name = names + k * NAME_SIZE;
    datamunge_text_snprintf(name, NAME_SIZE, "cluster %zu", k + 1);
    labels[k] = datamunge_text_of(name), cols[k] = pal[k % np];
    rows[k] = datamunge_cvec_f64_of(values + k * n, n);
    sum[k] = 0, cnt[k] = 0;
  }
  TRY_GOTO(datamunge_plot_stacked_bars(p, pos, n, rows, c, labels, c, cols, c, 1.0));
  for (i = 0; i < n; ++i) sum[arg[i]] += top[i], cnt[arg[i]] += 1;
  for (k = 0; k < c; ++k)
    if (cnt[k] > 0) {
      char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      datamunge_plot_format_value(sum[k] / cnt[k], 3, v, sizeof v);
      datamunge_text_appendf(&means, "%s%s", means.size ? ", " : "", v);
    }
  if (means.failed) {
    st = no_memory();
    goto done;
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.5, (double)n - 0.5));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Membership by observation")));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "mean largest membership by cluster: %s", means.data ? means.data : ""));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("observations, grouped by hard cluster")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("membership")));
done:
  datamunge_text_buffer_free(&means);
  datamunge_free(order);
  datamunge_free(top);
  datamunge_free(values);
  datamunge_free(sum);
  datamunge_free(rows);
  datamunge_free(names);
  datamunge_free(labels);
  datamunge_free(cols);
  return st;
}
