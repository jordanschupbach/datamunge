/** @file filter_plots.c
 *  @brief Estimator figures: tracks, innovations, ellipses, gains, particles and comparisons.
 */
#include <datamunge/filter/filter_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>
#include <datamunge/plot/render.h>
#include <datamunge/random/noncentral_distributions.h>

#include <fenv.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Capacity of a formatted axis or diagnostic value. */
#define FV DATAMUNGE_PLOT_FORMAT_VALUE_SIZE
/** @brief Double-precision pi for sampling ellipse outlines. */
#define FL_PI 3.141592653589793

/* ------------------------------------------------------------------ helpers */

/** @brief Reports failure to allocate figure scratch storage. */
static datamunge_status fl_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "filter plots: out of memory"); }

/** @brief Allocates a checked element array, including storage for empty workspaces. */
static void* fl_alloc(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

datamunge_status datamunge_filter_figure_layout(datamunge_filter_FigureKind kind, bool titled,
    datamunge_filter_FigureLayout* out) {
  static const datamunge_filter_FigureLayout layouts[] = {
    [DATAMUNGE_FILTER_FIGURE_INNOVATIONS] = {.panels=3,.width=1450,.height=460},
    [DATAMUNGE_FILTER_FIGURE_GAINS] = {.panels=2,.width=1200,.height=460},
    [DATAMUNGE_FILTER_FIGURE_PARTICLES] = {.panels=3,.width=1450,.height=470},
    [DATAMUNGE_FILTER_FIGURE_COMPARISON] = {.panels=2,.width=1300,.height=480},
  };
  if (!out || (size_t)kind >= sizeof(layouts) / sizeof(*layouts))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: unknown figure or missing layout");
  *out = layouts[kind];
  out->panel_width = out->width / out->panels;
  out->panel_height = out->height - (titled ? DATAMUNGE_PLOT_LAYOUT_TITLE_BAND : 0);
  return DATAMUNGE_OK;
}

/** @brief "%.2e" for very small or large magnitudes, else format_value(v, 3). */
static void fl_compact(double v, char* buf) {
  const double a = fabs(v);
  if (a != 0 && (a < 1e-3 || a >= 1e6)) {
    /* The C++ scientific formatter rounds to nearest independently of the caller's mode. */
    const int rounding = fegetround();
    const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
    datamunge_text_snprintf(buf, FV, "%.2e", v);
    if (restore) fesetround(rounding);
  } else {
    datamunge_plot_format_value(v, 3, buf, FV);
  }
}

/** @brief format_value(100 share, 1) followed by "%". */
static void fl_percent(double share, char* buf) {
  const size_t n = datamunge_plot_format_value(100 * share, 1, buf, FV - 1);
  buf[n] = '%', buf[n + 1] = '\0';
}

/** @brief Formats into a fresh string (numbers as in the C locale); NULL when out of memory. */
static char* fl_format(const char* format, ...) {
  datamunge_text_buffer b = {0};
  char* s = NULL;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (datamunge_text_take(&b, &s) != DATAMUNGE_OK) return NULL;
  return s;
}

/** @brief Sets a text from a fresh string and frees it. */
static datamunge_status fl_set(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, char* s) {
  datamunge_status st;
  if (!s) return fl_oom();
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

/** @brief Sets a builder text field from a terminated string. */
static datamunge_status fl_set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets the subtitle from a text buffer (consumed). */
static datamunge_status fl_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b) {
  const datamunge_status status = b->failed ? fl_oom()
      : datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return status;
}

/** @brief Draws one line layer from aligned coordinate ranges. */
static datamunge_status fl_line(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                const char* label, datamunge_plot_RGB color, double width) {
  return datamunge_plot_line(p, x, n, y, n, datamunge_text_of(label), color, width);
}

/** @brief Line layer with a fresh label string (freed). */
static datamunge_status fl_line_owned(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                      char* label, datamunge_plot_RGB color, double width) {
  datamunge_status st;
  if (!label) return fl_oom();
  st = datamunge_plot_line(p, x, n, y, n, datamunge_text_of(label), color, width);
  datamunge_free(label);
  return st;
}

/** @brief Draws one point layer from aligned coordinate ranges. */
static datamunge_status fl_points(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                  const char* label, datamunge_plot_RGB color, double size) {
  return datamunge_plot_points(p, x, n, y, n, datamunge_text_of(label), color, size);
}

/** @brief Sets horizontal bounds through the shared plot validator. */
static datamunge_status fl_xlim(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo, hi);
}

/** @brief Sets vertical bounds through the shared plot validator. */
static datamunge_status fl_ylim(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo, hi);
}

/** @brief Sets the logical size of a standalone panel. */
static void fl_size(datamunge_plot_PlotBuilder* p, size_t w, size_t h) {
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), w, h);
}

/** @brief Uses the class palette with a supplied opacity. */
static datamunge_plot_RGB fl_faded(size_t k, double a) {
  datamunge_plot_RGB c = datamunge_plot_class_color(k);
  c.alpha = a;
  return c;
}

/** @brief Reads one element using the signed stride of its row view. */
static double fl_at(datamunge_cvec_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }

/** @brief Clamps displayed values only when a vertical window is active. */
static double fl_window(double value, bool window, const double range[2]) {
  if (!window) return value;
  const double lo = range[0], hi = range[1];
  const double t = value < lo ? lo : value;
  return hi < t ? hi : t;
}

/** @brief First largest value of @p v (n > 0). */
static double fl_max(const double* v, size_t n) {
  double m = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (m < v[i]) m = v[i];
  return m;
}

/** @brief First smallest value of @p v (n > 0). */
static double fl_min(const double* v, size_t n) {
  double m = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (v[i] < m) m = v[i];
  return m;
}

/** @brief First smallest and last largest (std::ranges::minmax on NaN-free data). */
static void fl_minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

/** @brief Decade ticks for log10 data in [lo, hi] on one axis. */
static datamunge_status fl_log_ticks(datamunge_plot_PlotBuilder* p, int x, double min_value, double max_value) {
  datamunge_plot_AxisTicks t = {NULL, NULL, 0};
  datamunge_text* labels;
  size_t i;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_plot_log10_ticks(min_value, max_value, &t));
  labels = (datamunge_text*)fl_alloc(t.n, sizeof *labels);
  if (!labels) {
    datamunge_plot_AxisTicks_free(&t);
    return fl_oom();
  }
  for (i = 0; i < t.n; ++i) labels[i] = datamunge_text_of(t.labels[i]);
  st = x ? datamunge_plot_x_ticks(p, t.positions, t.n, labels, t.n) : datamunge_plot_y_ticks(p, t.positions, t.n, labels, t.n);
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&t);
  return st;
}

/** @brief Evaluates a central chi-square quantile for diagnostic bounds. */
static datamunge_status fl_chisq(double p, double df, double* out) {
  return datamunge_random_noncentral_chi_square_quantile(p, df, 0, 1, out);
}

/** @brief Appends a name view to a buffer. */
static void fl_append_text(datamunge_text_buffer* b, datamunge_text t) { datamunge_text_append(b, t); }

/* ------------------------------------------------------------------ dense matrix kernels */

/** @brief Diagnostic reused when matrix dimensions do not conform. */
static const char kShapes[] = "filter plots: matrix shapes do not match";

/** @brief S = H P Hᵀ + R (m x m) with the C++ checks (in their order). */
static datamunge_status fl_innovation_covariance(datamunge_filter_Rows P, datamunge_filter_Rows H,
                                                 datamunge_filter_Rows R, double* S) {
  size_t m, n, p0, i, j, k;
  double* hp;
  if (H.n == 0 || P.n == 0 || H.rows[0].size != P.n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, kShapes);
  m = H.n, n = H.rows[0].size, p0 = P.rows[0].size;
  if (n > SIZE_MAX / m) return fl_oom();
  for (i = 0; i < m; ++i)
    if (H.rows[i].size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, kShapes);
  for (k = 0; k < P.n; ++k)
    if (P.rows[k].size < p0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, kShapes);
  if (n == 0 || p0 != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, kShapes);
  if (R.n != m || (R.n != 0 && R.rows[0].size != m))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: R does not match H");
  for (i = 0; i < m; ++i)
    if (R.rows[i].size < m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: R does not match H");
  hp = (double*)fl_alloc(m * n, sizeof *hp);
  if (!hp) return fl_oom();
  for (i = 0; i < m; ++i)
    for (j = 0; j < n; ++j) hp[i * n + j] = 0;
  for (i = 0; i < m; ++i)
    for (k = 0; k < n; ++k)
      for (j = 0; j < n; ++j) hp[i * n + j] += fl_at(H.rows[i], k) * fl_at(P.rows[k], j);
  for (i = 0; i < m; ++i)
    for (j = 0; j < m; ++j) S[i * m + j] = 0;
  for (i = 0; i < m; ++i)
    for (k = 0; k < n; ++k)
      for (j = 0; j < m; ++j) S[i * m + j] += hp[i * n + k] * fl_at(H.rows[j], k);
  for (i = 0; i < m; ++i)
    for (j = 0; j < m; ++j) S[i * m + j] += fl_at(R.rows[i], j);
  datamunge_free(hp);
  return DATAMUNGE_OK;
}

/** @brief Exchanges two rows of a contiguous square matrix. */
static void fl_swap_rows(double* a, size_t n, size_t p, size_t c) {
  size_t j;
  for (j = 0; j < n; ++j) {
    const double t = a[p * n + j];
    a[p * n + j] = a[c * n + j], a[c * n + j] = t;
  }
}

/** @brief Gauss-Jordan inverse with partial pivoting of the n x n matrix @p a (destroyed). */
static datamunge_status fl_inverse(double* a, size_t n, double* inv) {
  size_t i, j, c, r;
  for (i = 0; i < n * n; ++i) inv[i] = 0;
  for (i = 0; i < n; ++i) inv[i * n + i] = 1;
  for (c = 0; c < n; ++c) {
    size_t p = c;
    double d;
    for (r = c + 1; r < n; ++r)
      if (fabs(a[r * n + c]) > fabs(a[p * n + c])) p = r;
    if (!(fabs(a[p * n + c]) > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: singular innovation covariance");
    if (p != c) fl_swap_rows(a, n, p, c), fl_swap_rows(inv, n, p, c);
    d = a[c * n + c];
    for (j = 0; j < n; ++j) a[c * n + j] /= d, inv[c * n + j] /= d;
    for (r = 0; r < n; ++r)
      if (r != c) {
        const double f = a[r * n + c];
        for (j = 0; j < n; ++j) a[r * n + j] -= f * a[c * n + j], inv[r * n + j] -= f * inv[c * n + j];
      }
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ track */

datamunge_status datamunge_filter_filter_track(const datamunge_filter_KalmanStateView* states, size_t n,
                                              size_t coordinate, double* mean, double* sd) {
  size_t k;
  for (k = 0; k < n; ++k) {
    const datamunge_filter_KalmanStateView* s = &states[k];
    double v;
    if (coordinate >= s->x.size || coordinate >= s->P.n || coordinate >= s->P.rows[coordinate].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter_track: a state lacks the coordinate");
    v = fl_at(s->P.rows[coordinate], coordinate);
    if (v < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter_track: negative variance");
    mean[k] = fl_at(s->x, coordinate), sd[k] = sqrt(v);
  }
  return DATAMUNGE_OK;
}

datamunge_filter_FilterTrackOptions datamunge_filter_FilterTrackOptions_default(void) {
  datamunge_filter_FilterTrackOptions o;
  o.time = NULL, o.n_time = 0;
  o.truth = NULL, o.n_truth = 0;
  o.measurements = NULL, o.n_measurements = 0;
  o.band_z = 2.0;
  o.y_range[0] = NAN, o.y_range[1] = NAN;
  o.y_label = datamunge_text_of("state");
  o.title = datamunge_text_of("Filter track");
  return o;
}

/** @brief Running range of the finite values displayed in a plot. */
typedef struct fl_span {
  double lo; /**< Smallest finite value observed. */
  double hi; /**< Largest finite value observed. */
} fl_span;

/** @brief Expands the running span for a finite plotted value. */
static void fl_span_add(fl_span* s, double v) {
  if (isfinite(v)) s->lo = v < s->lo ? v : s->lo, s->hi = s->hi < v ? v : s->hi;
}

datamunge_status datamunge_filter_plot_filter_track(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_filter_FilterTrack* tracks, size_t n_tracks,
                                                   const datamunge_filter_FilterTrackOptions* o) {
  static const datamunge_plot_RGB slate = {100, 116, 139, 1.0}, ink = {17, 24, 39, 1.0};
  size_t n, k, i;
  bool window, any_sd = false;
  double *buf = NULL, *t, *l, *u;
  fl_span span = {INFINITY, -INFINITY};
  datamunge_text_buffer sub = {0}, head = {0};
  char c[FV], c2[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n_tracks == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_track: no tracks");
  if (!(o->band_z >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_track: band_z must be non-negative");
  n = tracks[0].n_mean;
  for (k = 0; k < n_tracks; ++k)
    if (tracks[k].n_mean != n || (tracks[k].n_sd != 0 && tracks[k].n_sd != n))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_track: tracks differ in length");
  if ((o->n_truth != 0 && o->n_truth != n) || (o->n_measurements != 0 && o->n_measurements != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_filter_track: truth and measurements need one value per step");
  window = isfinite(o->y_range[0]) && isfinite(o->y_range[1]);
  if (window && !(o->y_range[1] > o->y_range[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_track: y_range must be increasing");
  if (o->n_time != 0 && o->n_time != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: one time per step");
  if (n > SIZE_MAX / 4) return fl_oom();
  buf = (double*)fl_alloc(4 * n, sizeof *buf);
  if (!buf) return fl_oom();
  t = buf, l = t + n, u = l + n;
  for (i = 0; i < n; ++i) t[i] = o->n_time ? o->time[i] : (double)(i + 1);
  for (k = 0; k < n_tracks; ++k) {
    const datamunge_filter_FilterTrack* tr = &tracks[k];
    if (tr->n_sd == 0 || o->band_z == 0) continue;
    for (i = 0; i < n; ++i)
      l[i] = fl_window(tr->mean[i] - o->band_z * tr->sd[i], window, o->y_range), u[i] = fl_window(tr->mean[i] + o->band_z * tr->sd[i], window, o->y_range);
    if ((st = datamunge_plot_ribbon(p, t, n, l, n, u, n, fl_faded(k, 0.14))) != DATAMUNGE_OK) goto done;
    for (i = 0; i < n; ++i) fl_span_add(&span, l[i]), fl_span_add(&span, u[i]);
  }
  if (o->n_measurements) {
    size_t m = 0;
    for (i = 0; i < n; ++i)
      if (isfinite(o->measurements[i])) l[m] = t[i], u[m] = fl_window(o->measurements[i], window, o->y_range), fl_span_add(&span, u[m]), ++m;
    if (m && (st = fl_points(p, l, u, m, "measurements", slate, 3.0)) != DATAMUNGE_OK) goto done;
  }
  if (o->n_truth) {
    for (i = 0; i < n; ++i) u[i] = fl_window(o->truth[i], window, o->y_range);
    if ((st = fl_line(p, t, u, n, "truth", ink, 1.6)) != DATAMUNGE_OK) goto done;
    for (i = 0; i < n; ++i) fl_span_add(&span, fl_window(o->truth[i], window, o->y_range));
  }
  for (k = 0; k < n_tracks; ++k) {
    const datamunge_filter_FilterTrack* tr = &tracks[k];
    double se = 0;
    size_t inside = 0;
    for (i = 0; i < n; ++i) u[i] = fl_window(tr->mean[i], window, o->y_range);
    if ((st = datamunge_plot_line(p, t, n, u, n, tr->name, datamunge_plot_class_color(k), 2.0)) != DATAMUNGE_OK)
      goto done;
    for (i = 0; i < n; ++i) fl_span_add(&span, fl_window(tr->mean[i], window, o->y_range));
    if (o->n_truth == 0) continue;
    for (i = 0; i < n; ++i) {
      const double e = tr->mean[i] - o->truth[i];
      se += e * e;
      if (tr->n_sd) inside += fabs(e) <= o->band_z * tr->sd[i];
    }
    if (sub.size) datamunge_text_appendf(&sub, ", ");
    fl_append_text(&sub, tr->name);
    fl_compact(sqrt(se / (double)n), c);
    datamunge_text_appendf(&sub, " %s", c);
    if (tr->n_sd) {
      fl_percent((double)inside / (double)n, c2);
      datamunge_text_appendf(&sub, " (%s)", c2);
    }
  }
  for (k = 0; k < n_tracks; ++k) any_sd = any_sd || tracks[k].n_sd != 0;
  if (window) {
    if ((st = fl_ylim(p, o->y_range[0], o->y_range[1] + 0.3 * (o->y_range[1] - o->y_range[0]))) != DATAMUNGE_OK) goto done;
  } else if (isfinite(span.lo)) {
    const double lo = span.lo, hi = span.hi;
    if ((st = fl_ylim(p, lo - 0.05 * (hi - lo + 1e-12), hi + 0.3 * (hi - lo + 1e-12))) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title)) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(p, DATAMUNGE_PLOT_X_LABEL, "time")) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->y_label)) != DATAMUNGE_OK) goto done;
  if (sub.size || sub.failed) {
    if (any_sd) {
      fl_compact(o->band_z, c);
      datamunge_text_appendf(&head, "RMSE (share inside \xC2\xB1%s sd): ", c);
    } else {
      datamunge_text_appendf(&head, "RMSE: ");
    }
    if (sub.failed) {
      st = fl_oom();
      goto done;
    }
    datamunge_text_append(&head, datamunge_text_n(sub.data,sub.size));
    if ((st = fl_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &head)) != DATAMUNGE_OK) goto done;
  }
  fl_size(p, 950, 520);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_text_buffer_free(&head);
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ innovations */

datamunge_status datamunge_filter_kalman_innovations(const datamunge_filter_KalmanStateView* predicted,
                                                    size_t n_predicted, datamunge_filter_Rows measurements,
                                                    datamunge_filter_Rows H, datamunge_filter_Rows R, double** nu_out,
                                                    double** S_out, size_t* m_out) {
  double *nu = NULL, *S = NULL;
  size_t m = H.n, k, i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (n_predicted != measurements.n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kalman_innovations: one predicted state per measurement");
  if (m && (n_predicted > SIZE_MAX / m / m)) return fl_oom();
  nu = (double*)fl_alloc(n_predicted * m, sizeof *nu);
  S = (double*)fl_alloc(n_predicted * m * m, sizeof *S);
  if (!nu || !S) {
    st = fl_oom();
    goto done;
  }
  for (k = 0; k < n_predicted; ++k) {
    const datamunge_filter_KalmanStateView* s = &predicted[k];
    if (H.n == 0 || H.rows[0].size != s->x.size || measurements.rows[k].size != H.n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kalman_innovations: shapes do not match H");
      goto done;
    }
    for (i = 0; i < m; ++i)
      if (H.rows[i].size != s->x.size) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kalman_innovations: shapes do not match H");
        goto done;
      }
    for (i = 0; i < m; ++i) {
      double hx = 0;
      for (j = 0; j < s->x.size; ++j) hx += fl_at(H.rows[i], j) * fl_at(s->x, j);
      nu[k * m + i] = fl_at(measurements.rows[k], i) - hx;
    }
    if ((st = fl_innovation_covariance(s->P, H, R, S + k * m * m)) != DATAMUNGE_OK) goto done;
  }
  *nu_out = nu, *S_out = S, *m_out = m;
  return DATAMUNGE_OK;
done:
  datamunge_free(nu);
  datamunge_free(S);
  return st;
}

datamunge_status datamunge_filter_normalized_innovation_squared(datamunge_filter_Rows nu, const datamunge_filter_Rows* S,
                                                               size_t n_S, double* out) {
  double *a = NULL, *inv = NULL;
  size_t cap = 0, k, i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (nu.n != n_S)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized_innovation_squared: one covariance per innovation");
  for (k = 0; k < n_S; ++k) {
    const size_t n = S[k].n;
    double q = 0;
    if (n != nu.rows[k].size) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized_innovation_squared: covariance shape does not match");
      goto done;
    }
    if (n && n > SIZE_MAX / n) {
      st = fl_oom();
      goto done;
    }
    for (i = 0; i < n; ++i)
      if (S[k].rows[i].size != n) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter plots: matrix is not square");
        goto done;
      }
    if (n * n > cap) {
      datamunge_free(a), datamunge_free(inv);
      a = (double*)fl_alloc(n * n, sizeof *a);
      inv = (double*)fl_alloc(n * n, sizeof *inv);
      if (!a || !inv) {
        st = fl_oom();
        goto done;
      }
      cap = n * n;
    }
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j) a[i * n + j] = fl_at(S[k].rows[i], j);
    if ((st = fl_inverse(a, n, inv)) != DATAMUNGE_OK) goto done;
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j) q += fl_at(nu.rows[k], i) * inv[i * n + j] * fl_at(nu.rows[k], j);
    out[k] = q;
  }
done:
  datamunge_free(a);
  datamunge_free(inv);
  return st;
}

datamunge_status datamunge_filter_plot_innovations(datamunge_plot_PlotBuilder* pa, datamunge_plot_PlotBuilder* pb,
                                                  datamunge_plot_PlotBuilder* pc, datamunge_filter_Rows in_nu,
                                                  const datamunge_filter_Rows* in_S, size_t n_S, size_t max_lag) {
  static const datamunge_plot_RGB band = {37, 99, 235, 0.15}, red = {220, 38, 38, 1.0}, green = {22, 163, 74, 1.0},
                                  green_band = {22, 163, 74, 0.25};
  const size_t n = in_nu.n;
  size_t m, k, l, L, inside = 0, above = 0;
  double *buf = NULL, *nis, *t, *v, *lo, *hi, *z, *lags, *acf;
  double mean = 0, c0 = 0, bound, dof, plo, phi, alo, ahi, avg = 0;
  datamunge_text_buffer outside = {0};
  char c1[FV], c2[FV], c3[FV], c4[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_innovations: need at least three steps");
  if (max_lag == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_innovations: max_lag must be positive");
  if (n > SIZE_MAX / 8) return fl_oom();
  buf = (double*)fl_alloc(8 * n, sizeof *buf);
  if (!buf) return fl_oom();
  nis = buf, t = nis + n, v = t + n, lo = v + n, hi = lo + n, z = hi + n, lags = z + n, acf = lags + n;
  if ((st = datamunge_filter_normalized_innovation_squared(in_nu, in_S, n_S, nis)) != DATAMUNGE_OK) goto done;
  m = in_nu.rows[0].size;
  for (k = 0; k < n; ++k) {
    double b;
    if (in_nu.rows[k].size == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_innovations: empty innovation");
      goto done;
    }
    t[k] = (double)(k + 1), v[k] = fl_at(in_nu.rows[k], 0);
    b = 2 * sqrt(fl_at(in_S[k].rows[0], 0));
    lo[k] = -b, hi[k] = b, inside += fabs(v[k]) <= b;
  }
  if ((st = datamunge_plot_ribbon(pa, t, n, lo, n, hi, n, band)) != DATAMUNGE_OK) goto done;
  if ((st = fl_line(pa, t, v, n, "innovation", datamunge_plot_class_color(0), 1.4)) != DATAMUNGE_OK) goto done;
  if ((st = fl_points(pa, t, v, n, "", datamunge_plot_class_color(0), 3.0)) != DATAMUNGE_OK) goto done;
  {
    const double h = fl_max(hi, n), vm = fl_max(v, n), lm = fl_min(lo, n), vn = fl_min(v, n);
    const double top = h < vm ? vm : h, bottom = vn < lm ? vn : lm;
    if ((st = fl_ylim(pa, bottom - 0.05 * (top - bottom), top + 0.1 * (top - bottom))) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_TITLE, "Innovation and \xC2\xB1" "2\xE2\x88\x9AS")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_Y_LABEL, m > 1 ? "innovation, component 1" : "innovation")) != DATAMUNGE_OK)
    goto done;
  fl_percent((double)inside / (double)n, c1);
  if ((st = fl_set(pa, DATAMUNGE_PLOT_SUBTITLE,
                   fl_format("%zu of %zu inside \xC2\xB1" "2\xE2\x88\x9AS (%s)", inside, n, c1))) != DATAMUNGE_OK)
    goto done;
  /* Autocorrelation of the normalized first component. */
  for (k = 0; k < n; ++k) z[k] = v[k] / sqrt(fl_at(in_S[k].rows[0], 0));
  for (k = 0; k < n; ++k) mean += z[k] / (double)n;
  for (k = 0; k < n; ++k) c0 += (z[k] - mean) * (z[k] - mean);
  L = n - 1 < max_lag ? n - 1 : max_lag;
  bound = 1.96 / sqrt((double)n);
  for (l = 1; l <= L; ++l) {
    double c = 0;
    for (k = l; k < n; ++k) c += (z[k] - mean) * (z[k - l] - mean);
    lags[l - 1] = (double)l, acf[l - 1] = c0 > 0 ? c / c0 : 0;
    if (fabs(acf[l - 1]) > bound) datamunge_text_appendf(&outside, "%s%zu", outside.size ? ", " : "", l);
  }
  if ((st = datamunge_plot_bars(pb, lags, L, acf, L, datamunge_text_of(""), datamunge_plot_class_color(0), 0.5)) !=
      DATAMUNGE_OK)
    goto done;
  {
    const double bx[2] = {0.5, (double)L + 0.5}, up[2] = {bound, bound}, down[2] = {-bound, -bound};
    double ab = bound;
    const double amin = fabs(fl_min(acf, L)), amax = fabs(fl_max(acf, L));
    if ((st = fl_line(pb, bx, up, 2, "", red, 1.2)) != DATAMUNGE_OK) goto done;
    if ((st = fl_line(pb, bx, down, 2, "", red, 1.2)) != DATAMUNGE_OK) goto done;
    if (ab < amin) ab = amin;
    if (ab < amax) ab = amax;
    if ((st = fl_ylim(pb, -1.1 * ab, 1.3 * ab)) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_TITLE, "Autocorrelation of \xCE\xBD/\xE2\x88\x9AS")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_X_LABEL, "lag")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_Y_LABEL, "autocorrelation")) != DATAMUNGE_OK) goto done;
  fl_compact(bound, c1);
  if (outside.size == 0 && !outside.failed) {
    st = fl_set(pb, DATAMUNGE_PLOT_SUBTITLE, fl_format("no lag outside \xC2\xB1%s", c1));
  } else {
    char* list = NULL;
    if ((st = datamunge_text_take(&outside, &list)) != DATAMUNGE_OK) goto done;
    st = fl_set(pb, DATAMUNGE_PLOT_SUBTITLE, fl_format("outside \xC2\xB1%s at lag %s", c1, list));
    datamunge_free(list);
  }
  if (st != DATAMUNGE_OK) goto done;
  /* NIS with chi-square limits. */
  dof = (double)m;
  if ((st = fl_chisq(0.025, dof, &plo)) != DATAMUNGE_OK) goto done;
  if ((st = fl_chisq(0.975, dof, &phi)) != DATAMUNGE_OK) goto done;
  if ((st = fl_chisq(0.025, dof * (double)n, &alo)) != DATAMUNGE_OK) goto done;
  alo /= (double)n;
  if ((st = fl_chisq(0.975, dof * (double)n, &ahi)) != DATAMUNGE_OK) goto done;
  ahi /= (double)n;
  for (k = 0; k < n; ++k) avg += nis[k] / (double)n, above += nis[k] > phi;
  {
    const double ex[2] = {1, (double)n}, ph[2] = {phi, phi}, pl[2] = {plo, plo}, al[2] = {alo, alo},
                 ah[2] = {ahi, ahi}, av[2] = {avg, avg};
    const double nm = fl_max(nis, n);
    if ((st = fl_line(pc, ex, ph, 2, "95% per step", red, 1.2)) != DATAMUNGE_OK) goto done;
    if ((st = fl_line(pc, ex, pl, 2, "", red, 1.2)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_ribbon(pc, ex, 2, al, 2, ah, 2, green_band)) != DATAMUNGE_OK) goto done;
    if ((st = fl_line(pc, ex, av, 2, "time average", green, 2.0)) != DATAMUNGE_OK) goto done;
    if ((st = fl_points(pc, t, nis, n, "NIS", datamunge_plot_class_color(0), 3.0)) != DATAMUNGE_OK) goto done;
    if ((st = fl_ylim(pc, 0, (nm < phi ? phi : nm) * 1.3)) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pc, DATAMUNGE_PLOT_TITLE, "Normalized innovation squared")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pc, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set(pc, DATAMUNGE_PLOT_Y_LABEL, fl_format("NIS (\xCF\x87\xC2\xB2 with %zu df)", m))) != DATAMUNGE_OK)
    goto done;
  fl_compact(avg, c1), fl_compact(alo, c2), fl_compact(ahi, c3), fl_compact(phi, c4);
  st = fl_set(pc, DATAMUNGE_PLOT_SUBTITLE,
              fl_format("mean %s (95%% range %s to %s); %zu of %zu above %s", c1, c2, c3, above, n, c4));
done:
  datamunge_text_buffer_free(&outside);
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ ellipses */

datamunge_status datamunge_filter_state_ellipse(const datamunge_filter_KalmanStateView* s, size_t i, size_t j,
                                               double mean[2], double cov[4]) {
  if (i >= s->x.size || j >= s->x.size || s->P.n < s->x.size || s->P.rows[i].size <= (i < j ? j : i) ||
      s->P.rows[j].size <= (i < j ? j : i))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "state_ellipse: the state lacks a coordinate");
  mean[0] = fl_at(s->x, i), mean[1] = fl_at(s->x, j);
  cov[0] = fl_at(s->P.rows[i], i), cov[1] = fl_at(s->P.rows[i], j);
  cov[2] = fl_at(s->P.rows[j], i), cov[3] = fl_at(s->P.rows[j], j);
  return DATAMUNGE_OK;
}

datamunge_filter_CovarianceEllipseOptions datamunge_filter_CovarianceEllipseOptions_default(void) {
  datamunge_filter_CovarianceEllipseOptions o;
  o.level = 0.95;
  o.band_center = NAN, o.band_sd = NAN;
  o.band_name = datamunge_text_of("measurement");
  o.connect_means = false;
  o.x_label = datamunge_text_of("x"), o.y_label = datamunge_text_of("y");
  o.title = datamunge_text_of("Covariance ellipses");
  return o;
}

/** @brief Compares borrowed label bytes and lengths. */
static bool fl_text_eq(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

datamunge_status datamunge_filter_plot_covariance_ellipses(datamunge_plot_PlotBuilder* p,
                                                          const datamunge_filter_CovarianceEllipse* es, size_t n,
                                                          const datamunge_filter_CovarianceEllipseOptions* o) {
  enum { Q = 121 };
  static const datamunge_plot_RGB band = {245, 158, 11, 0.22}, band_line = {217, 119, 6, 1.0},
                                  path = {148, 163, 184, 1.0};
  size_t* name_of = NULL; /* ellipse -> index of its name among the distinct names */
  size_t* first = NULL;   /* distinct name -> first ellipse with it */
  double *areas = NULL, *px = NULL, *py = NULL;
  char* labelled = NULL;
  size_t n_names = 0, k, q, i;
  double r, xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY, sx, sy;
  datamunge_text_buffer sub = {0};
  char c[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_covariance_ellipses: no ellipses");
  if (!(o->level > 0 && o->level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_covariance_ellipses: level must lie in (0, 1)");
  r = sqrt(-2 * log(1 - o->level)); /* chi-square(2) quantile, square-rooted */
  if (n > SIZE_MAX / Q) return fl_oom();
  name_of = (size_t*)fl_alloc(n, sizeof *name_of);
  first = (size_t*)fl_alloc(n, sizeof *first);
  areas = (double*)fl_alloc(n, sizeof *areas);
  labelled = (char*)fl_alloc(n, 1);
  px = (double*)fl_alloc(n * Q, sizeof *px);
  py = (double*)fl_alloc(n * Q, sizeof *py);
  if (!name_of || !first || !areas || !labelled || !px || !py) {
    st = fl_oom();
    goto done;
  }
  for (k = 0; k < n; ++k) {
    for (i = 0; i < n_names; ++i)
      if (fl_text_eq(es[first[i]].name, es[k].name)) break;
    if (i == n_names) first[n_names] = k, areas[n_names] = 0, labelled[n_names] = 0, ++n_names;
    name_of[k] = i;
  }
  if (isfinite(o->band_center)) {
    double v;
    if (!(o->band_sd > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_covariance_ellipses: band_sd must be positive");
      goto done;
    }
    v = o->band_center - 3 * o->band_sd, xlo = v < xlo ? v : xlo;
    v = o->band_center + 3 * o->band_sd, xhi = xhi < v ? v : xhi;
  }
  for (k = 0; k < n; ++k) {
    const datamunge_filter_CovarianceEllipse* e = &es[k];
    const double a = e->cov[0][0], b = 0.5 * (e->cov[0][1] + e->cov[1][0]), d = e->cov[1][1];
    const double disc_in = 0.25 * (a - d) * (a - d) + b * b;
    const double tr = 0.5 * (a + d), disc = sqrt(0.0 < disc_in ? disc_in : 0.0);
    const double l1 = tr + disc, l2 = tr - disc;
    double th, s1, s2;
    if (!(l2 >= -1e-12 * (1.0 < l1 ? l1 : 1.0)) || !isfinite(l1)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_covariance_ellipses: covariance must be positive semi-definite");
      goto done;
    }
    th = 0.5 * atan2(2 * b, a - d), s1 = sqrt(l1 < 0.0 ? 0.0 : l1), s2 = sqrt(l2 < 0.0 ? 0.0 : l2);
    for (q = 0; q < Q; ++q) {
      const double u = 2 * FL_PI * (double)q / 120, cx = r * s1 * cos(u), cy = r * s2 * sin(u);
      const double x = e->mean[0] + cx * cos(th) - cy * sin(th), y = e->mean[1] + cx * sin(th) + cy * cos(th);
      px[k * Q + q] = x, py[k * Q + q] = y;
      xlo = x < xlo ? x : xlo, xhi = xhi < x ? x : xhi, ylo = y < ylo ? y : ylo, yhi = yhi < y ? y : yhi;
    }
    areas[name_of[k]] = FL_PI * r * r * s1 * s2;
  }
  if (!isfinite(ylo)) ylo = -1, yhi = 1;
  sx = xhi - xlo < 1e-12 ? 1e-12 : xhi - xlo, sy = yhi - ylo < 1e-12 ? 1e-12 : yhi - ylo;
  ylo -= 0.05 * sy, yhi += 0.35 * sy;
  if (isfinite(o->band_center)) {
    /* One-dimensional half-width covering `level`: the normal quantile of (1 + level)/2, by bisection on erf. */
    double lo = 0, hi = 10, w;
    int it;
    for (it = 0; it < 200; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (erf(mid / sqrt(2.0)) < o->level)
        lo = mid;
      else
        hi = mid;
    }
    w = 0.5 * (lo + hi) * o->band_sd;
    {
      const double left = o->band_center - w, right = o->band_center + w, bx[2] = {o->band_center, o->band_center},
                   by[2] = {ylo, yhi};
      if ((st = datamunge_plot_rectangles(p, &left, 1, &ylo, 1, &right, 1, &yhi, 1, o->band_name, band)) != DATAMUNGE_OK)
        goto done;
      if ((st = fl_line(p, bx, by, 2, "", band_line, 1.2)) != DATAMUNGE_OK) goto done;
    }
  }
  if (o->connect_means && n > 1) {
    double* mx = (double*)fl_alloc(2 * n, sizeof *mx);
    if (!mx) {
      st = fl_oom();
      goto done;
    }
    for (k = 0; k < n; ++k) mx[k] = es[k].mean[0], mx[n + k] = es[k].mean[1];
    st = fl_line(p, mx, mx + n, n, "", path, 1.0);
    datamunge_free(mx);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (k = 0; k < n; ++k) {
    const size_t ni = name_of[k];
    const datamunge_plot_RGB col = datamunge_plot_class_color(ni);
    if ((st = datamunge_plot_line(p, px + k * Q, Q, py + k * Q, Q, labelled[ni] ? datamunge_text_of("") : es[k].name,
                                  col, 2.0)) != DATAMUNGE_OK)
      goto done;
    if ((st = fl_points(p, &es[k].mean[0], &es[k].mean[1], 1, "", col, 4.0)) != DATAMUNGE_OK) goto done;
    labelled[ni] = 1;
  }
  datamunge_plot_format_value(100 * o->level, 1, c, sizeof c);
  datamunge_text_appendf(&sub, "%s%% ellipses", c);
  for (i = 0; i < n_names; ++i) {
    datamunge_text_appendf(&sub, "%s ", i ? "," : "; area");
    fl_append_text(&sub, es[first[i]].name);
    fl_compact(areas[i], c);
    datamunge_text_appendf(&sub, " %s", c);
  }
  if ((st = fl_xlim(p, xlo - 0.05 * sx, xhi + 0.05 * sx)) != DATAMUNGE_OK) goto done;
  if ((st = fl_ylim(p, ylo, yhi)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title)) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o->x_label)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->y_label)) != DATAMUNGE_OK) goto done;
  fl_size(p, 760, 600);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(name_of);
  datamunge_free(first);
  datamunge_free(areas);
  datamunge_free(labelled);
  datamunge_free(px);
  datamunge_free(py);
  return st;
}

/* ------------------------------------------------------------------ gain */

datamunge_status datamunge_filter_kalman_gain(datamunge_filter_Rows P, datamunge_filter_Rows H, datamunge_filter_Rows R,
                                             double** out, size_t* rows_out, size_t* cols_out) {
  size_t m, n, rows, i, j, k;
  double *S = NULL, *inv = NULL, *pht = NULL, *K = NULL;
  datamunge_status st;
  if (H.n == 0 || P.n != H.rows[0].size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kalman_gain: P does not match H");
  m = H.n, n = H.rows[0].size, rows = P.n;
  if (m > SIZE_MAX / m || n > SIZE_MAX / m || rows > SIZE_MAX / m) return fl_oom();
  S = (double*)fl_alloc(m * m, sizeof *S);
  inv = (double*)fl_alloc(m * m, sizeof *inv);
  pht = (double*)fl_alloc(rows * m, sizeof *pht);
  K = (double*)fl_alloc(rows * m, sizeof *K);
  if (!S || !inv || !pht || !K) {
    st = fl_oom();
    goto fail;
  }
  if ((st = fl_innovation_covariance(P, H, R, S)) != DATAMUNGE_OK) goto fail;
  if ((st = fl_inverse(S, m, inv)) != DATAMUNGE_OK) goto fail;
  /* P Hᵀ (rows x m), then times S⁻¹. Every P row holds at least n values (checked above). */
  for (i = 0; i < rows * m; ++i) pht[i] = 0, K[i] = 0;
  for (i = 0; i < rows; ++i)
    for (k = 0; k < n; ++k)
      for (j = 0; j < m; ++j) pht[i * m + j] += fl_at(P.rows[i], k) * fl_at(H.rows[j], k);
  for (i = 0; i < rows; ++i)
    for (k = 0; k < m; ++k)
      for (j = 0; j < m; ++j) K[i * m + j] += pht[i * m + k] * inv[k * m + j];
  datamunge_free(S);
  datamunge_free(inv);
  datamunge_free(pht);
  *out = K, *rows_out = rows, *cols_out = m;
  return DATAMUNGE_OK;
fail:
  datamunge_free(S);
  datamunge_free(inv);
  datamunge_free(pht);
  datamunge_free(K);
  return st;
}

/** @brief P.at(i).at(i) with std::vector::at()'s out_of_range messages. */
static datamunge_status fl_diag_at(const datamunge_filter_KalmanStateView* s, size_t i, double* out) {
  if (i >= s->P.n)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)",
                           i, s->P.n);
  if (i >= s->P.rows[i].size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)",
                           i, s->P.rows[i].size);
  *out = fl_at(s->P.rows[i], i);
  return DATAMUNGE_OK;
}

/** @brief Borrows coordinate @p i's name or writes its default label into @p fallback. */
static datamunge_text fl_name(const datamunge_text* names, size_t n_names, size_t i, char fallback[FV]) {
  if (n_names) return names[i];
  datamunge_text_snprintf(fallback, FV, "x%zu", i);
  return datamunge_text_of(fallback);
}

/** @brief Adds a line with a length-aware label and releases the label buffer. */
static datamunge_status fl_line_buffer(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
    datamunge_text_buffer* label, datamunge_plot_RGB color, double width) {
  const datamunge_status status = label->failed ? fl_oom()
      : datamunge_plot_line(p, x, n, y, n, datamunge_text_n(label->data,label->size), color, width);
  datamunge_text_buffer_free(label);
  return status;
}

datamunge_status datamunge_filter_plot_gain_traces(datamunge_plot_PlotBuilder* pa, datamunge_plot_PlotBuilder* pb,
                                                  const datamunge_filter_Rows* gains, size_t n,
                                                  const datamunge_filter_KalmanStateView* filtered, size_t n_filtered,
                                                  const datamunge_filter_KalmanStateView* predicted,
                                                  size_t n_predicted, const datamunge_text* names, size_t n_names) {
  size_t rows, cols, d, i, j, k, settled = 1;
  double *buf = NULL, *t, *v, *f, *pv;
  double glo = INFINITY, ghi = -INFINITY, lo = INFINITY, hi = -INFINITY;
  datamunge_text_buffer fin = {0}, vs = {0}, label = {0};
  char c[FV], fallback[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0 || n_filtered != n || (n_predicted != 0 && n_predicted != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: one gain and state per step");
  rows = gains[0].n, cols = rows ? gains[0].rows[0].size : 0;
  if (rows == 0 || cols == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: empty gain");
  for (k = 0; k < n; ++k) {
    if (gains[k].n != rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: gains differ in shape");
    for (i = 0; i < rows; ++i)
      if (gains[k].rows[i].size != cols)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: gains differ in shape");
  }
  d = filtered[0].x.size;
  if ((n_names != 0 && n_names != d) || (n_names != 0 && cols == 1 && rows > n_names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: one name per state coordinate");
  if (n > SIZE_MAX / 4) return fl_oom();
  buf = (double*)fl_alloc(4 * n, sizeof *buf);
  if (!buf) return fl_oom();
  t = buf, v = t + n, f = v + n, pv = f + n;
  for (k = 0; k < n; ++k) t[k] = (double)(k + 1);
  for (i = 0; i < rows; ++i)
    for (j = 0; j < cols; ++j) {
      size_t s = n;
      const double last = fl_at(gains[n - 1].rows[i], j);
      for (k = 0; k < n; ++k) {
        v[k] = fl_at(gains[k].rows[i], j);
        glo = v[k] < glo ? v[k] : glo, ghi = ghi < v[k] ? v[k] : ghi;
      }
      if (cols == 1) {
        datamunge_text_appendf(&label, "K[%zu] (", i);
        datamunge_text_append(&label, fl_name(names, n_names, i, fallback));
        datamunge_text_append(&label, datamunge_text_of(")"));
        st = fl_line_buffer(pa, t, v, n, &label, datamunge_plot_class_color(i * cols + j), 2.0);
      } else {
        st = fl_line_owned(pa, t, v, n, fl_format("K[%zu][%zu]", i, j), datamunge_plot_class_color(i * cols + j), 2.0);
      }
      if (st != DATAMUNGE_OK) goto done;
      datamunge_text_appendf(&fin, "%s", fin.size ? ", " : "final ");
      if (cols == 1 && rows > 1)
        datamunge_text_appendf(&fin, "K[%zu]", i);
      else
        datamunge_text_appendf(&fin, "K[%zu][%zu]", i, j);
      fl_compact(last, c);
      datamunge_text_appendf(&fin, " %s", c);
      /* Settling: first step after which this entry stays within 1% of its final value. */
      while (s > 0 && fabs(v[s - 1] - last) <= 0.01 * fabs(last)) --s;
      settled = settled < s + 1 ? s + 1 : settled;
    }
  {
    const double base = glo < 0.0 ? glo : 0.0;
    if ((st = fl_ylim(pa, base, ghi + 0.35 * (ghi - base + 1e-12))) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_TITLE, "Kalman gain")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_Y_LABEL, "gain entry")) != DATAMUNGE_OK) goto done;
  if (settled <= n) datamunge_text_appendf(&fin, "; within 1%% of final from step %zu", settled);
  if ((st = fl_set_buffer(pa, DATAMUNGE_PLOT_SUBTITLE, &fin)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < d; ++i) {
    datamunge_plot_RGB col = datamunge_plot_class_color(i);
    double last;
    for (k = 0; k < n; ++k) {
      double x = 0.0;
      if ((st = fl_diag_at(&filtered[k], i, &x)) != DATAMUNGE_OK) goto done;
      if (!(x > 0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: variances must be positive");
        goto done;
      }
      f[k] = log10(x), lo = f[k] < lo ? f[k] : lo, hi = hi < f[k] ? f[k] : hi;
      if (n_predicted) {
        double q = 0.0;
        if ((st = fl_diag_at(&predicted[k], i, &q)) != DATAMUNGE_OK) goto done;
        if (!(q > 0)) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gain_traces: variances must be positive");
          goto done;
        }
        pv[k] = log10(q), lo = pv[k] < lo ? pv[k] : lo, hi = hi < pv[k] ? pv[k] : hi;
      }
    }
    const datamunge_text name = fl_name(names, n_names, i, fallback);
    if (n_predicted) {
      col.alpha = 0.4;
      datamunge_text_append(&label, name);
      datamunge_text_append(&label, datamunge_text_of(" predicted"));
      if ((st = fl_line_buffer(pb, t, pv, n, &label, col, 1.4)) != DATAMUNGE_OK) goto done;
    }
    datamunge_text_append(&label, name);
    datamunge_text_append(&label, datamunge_text_of(" filtered"));
    if ((st = fl_line_buffer(pb, t, f, n, &label, datamunge_plot_class_color(i), 2.0)) !=
        DATAMUNGE_OK)
      goto done;
    last = fl_at(filtered[n - 1].P.rows[i], i);
    fl_compact(last, c);
    datamunge_text_append(&vs, datamunge_text_of(vs.size ? ", " : "final variance "));
    datamunge_text_append(&vs, name);
    datamunge_text_appendf(&vs, " %s", c);
  }
  {
    const double top = hi < lo + 1e-9 ? lo + 1e-9 : hi;
    if ((st = fl_log_ticks(pb, 0, pow(10.0, lo), pow(10.0, top))) != DATAMUNGE_OK) goto done;
    if ((st = fl_ylim(pb, lo - 0.05 * (hi - lo + 1e-9), hi + 0.35 * (hi - lo + 1e-9))) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_TITLE, "State variance")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pb, DATAMUNGE_PLOT_Y_LABEL, "variance (log scale)")) != DATAMUNGE_OK) goto done;
  st = fl_set_buffer(pb, DATAMUNGE_PLOT_SUBTITLE, &vs);
done:
  datamunge_text_buffer_free(&fin);
  datamunge_text_buffer_free(&vs);
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ particles */

datamunge_status datamunge_filter_particle_step(const datamunge_cvec_f64* particles, size_t n, size_t coordinate,
                                               double* values) {
  size_t i;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "particle_step: no update yet");
  for (i = 0; i < n; ++i) {
    if (coordinate >= particles[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "particle_step: missing coordinate");
    values[i] = fl_at(particles[i], coordinate);
  }
  return DATAMUNGE_OK;
}

datamunge_filter_ParticlePlotOptions datamunge_filter_ParticlePlotOptions_default(void) {
  datamunge_filter_ParticlePlotOptions o;
  o.truth = NULL, o.n_truth = 0;
  o.max_drawn = 100;
  o.y_range[0] = NAN, o.y_range[1] = NAN;
  o.histogram_steps = NULL, o.n_histogram_steps = 0;
  o.y_label = datamunge_text_of("state");
  return o;
}

datamunge_status datamunge_filter_plot_particle_filter(datamunge_plot_PlotBuilder* pc, datamunge_plot_PlotBuilder* pe,
                                                      datamunge_plot_PlotBuilder* ph,
                                                      const datamunge_filter_ParticleStep* steps, size_t T,
                                                      const datamunge_filter_ParticlePlotOptions* o) {
  enum { BINS = 24 };
  static const datamunge_plot_RGB cloud = {100, 116, 139, 0.25}, ink = {17, 24, 39, 1.0}, grey = {148, 163, 184, 1.0},
                                  red = {220, 38, 38, 1.0};
  size_t N, k, i, stride, drawn, nlow = 0, nc = 0;
  bool window;
  double *w = NULL, *buf = NULL, *mean, *ess, *time, *dm, *cx = NULL, *cy = NULL;
  datamunge_text_buffer low = {0}, top = {0};
  char c1[FV], c2[FV];
  size_t default_steps[3];
  const size_t* hsteps;
  size_t n_hsteps;
  datamunge_status st = DATAMUNGE_OK;
  if (T == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: no steps");
  N = steps[0].n_values;
  if (N == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: no particles");
  if (o->n_truth != 0 && o->n_truth != T)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: one true value per step");
  if (T > SIZE_MAX / N || T > SIZE_MAX / 4) return fl_oom();
  w = (double*)fl_alloc(T * N, sizeof *w);
  buf = (double*)fl_alloc(4 * T, sizeof *buf);
  if (!w || !buf) {
    st = fl_oom();
    goto done;
  }
  mean = buf, ess = mean + T, time = ess + T, dm = time + T;
  for (k = 0; k < T; ++k) {
    const datamunge_filter_ParticleStep* s = &steps[k];
    double sum = 0, sq = 0;
    if (s->n_values != N || s->n_weights != N) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: the particle count must not change");
      goto done;
    }
    for (i = 0; i < N; ++i) {
      const double x = s->weights[i];
      if (!(x >= 0) || !isfinite(x)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: weights must be non-negative");
        goto done;
      }
      sum += x;
    }
    if (!(sum > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: all weights are zero");
      goto done;
    }
    mean[k] = 0;
    for (i = 0; i < N; ++i) {
      const double v = s->weights[i] / sum;
      w[k * N + i] = v, mean[k] += v * s->values[i], sq += v * v;
    }
    ess[k] = 1 / sq, time[k] = (double)(k + 1);
  }
  /* 1. Cloud. */
  {
    const size_t q = o->max_drawn ? 1 + (N - 1) / o->max_drawn : N - 1;
    stride = q < 1 ? 1 : q;
  }
  window = isfinite(o->y_range[0]) && isfinite(o->y_range[1]);
  if (window && !(o->y_range[1] > o->y_range[0])) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: y_range must be increasing");
    goto done;
  }
  drawn = 1 + (N - 1) / stride;
  if (T > SIZE_MAX / drawn) {
    st = fl_oom();
    goto done;
  }
  cx = (double*)fl_alloc(T * drawn, sizeof *cx);
  cy = (double*)fl_alloc(T * drawn, sizeof *cy);
  if (!cx || !cy) {
    st = fl_oom();
    goto done;
  }
  for (k = 0; k < T; ++k)
    for (i = 0; i < N; i += stride) cx[nc] = time[k], cy[nc] = fl_window(steps[k].values[i], window, o->y_range), ++nc;
  if ((st = fl_points(pc, cx, cy, nc, "particles", cloud, 2.2)) != DATAMUNGE_OK) goto done;
  if (o->n_truth && (st = fl_line(pc, time, o->truth, T, "truth", ink, 1.6)) != DATAMUNGE_OK) goto done;
  for (k = 0; k < T; ++k) dm[k] = fl_window(mean[k], window, o->y_range);
  if ((st = fl_line(pc, time, dm, T, "weighted mean", datamunge_plot_class_color(1), 2.0)) != DATAMUNGE_OK) goto done;
  {
    double lo, hi, tlo, thi;
    fl_minmax(cy, nc, &lo, &hi);
    if (window) {
      tlo = o->y_range[0], thi = o->y_range[1];
    } else if (o->n_truth == 0) {
      tlo = lo, thi = hi;
    } else {
      const double tm = fl_min(o->truth, T), tM = fl_max(o->truth, T);
      tlo = tm < lo ? tm : lo;
      thi = hi < tM ? tM : hi;
    }
    if ((st = fl_ylim(pc, tlo - (window ? 0 : 0.05) * (thi - tlo + 1e-12), thi + 0.3 * (thi - tlo + 1e-12))) !=
        DATAMUNGE_OK)
      goto done;
  }
  if ((st = fl_set_text(pc, DATAMUNGE_PLOT_TITLE, "Particles before resampling")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pc, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(pc, DATAMUNGE_PLOT_Y_LABEL, o->y_label)) != DATAMUNGE_OK) goto done;
  if (o->n_truth) {
    double se = 0;
    for (k = 0; k < T; ++k) se += (mean[k] - o->truth[k]) * (mean[k] - o->truth[k]);
    fl_compact(sqrt(se / (double)T), c1);
    st = fl_set(pc, DATAMUNGE_PLOT_SUBTITLE, fl_format("mean RMSE %s; %zu of %zu drawn", c1, drawn, N));
  } else {
    st = fl_set(pc, DATAMUNGE_PLOT_SUBTITLE, fl_format("%zu of %zu particles drawn", drawn, N));
  }
  if (st != DATAMUNGE_OK) goto done;
  /* 2. ESS. */
  {
    const double ex[2] = {1, (double)T}, en[2] = {(double)N, (double)N}, e10[2] = {(double)N / 10, (double)N / 10};
    double elo, ehi;
    if ((st = fl_line(pe, ex, en, 2, "N", grey, 1.2)) != DATAMUNGE_OK) goto done;
    if ((st = fl_line(pe, ex, e10, 2, "N/10", red, 1.2)) != DATAMUNGE_OK) goto done;
    if ((st = fl_line(pe, time, ess, T, "ESS", datamunge_plot_class_color(0), 2.0)) != DATAMUNGE_OK) goto done;
    if ((st = fl_points(pe, time, ess, T, "", datamunge_plot_class_color(0), 3.0)) != DATAMUNGE_OK) goto done;
    for (k = 0; k < T; ++k)
      if (ess[k] < (double)N / 10) {
        if (++nlow <= 6) datamunge_text_appendf(&low, "%s%zu", low.size ? ", " : "", k + 1);
      }
    if (nlow > 6) datamunge_text_appendf(&low, " (+%zu more)", nlow - 6);
    fl_minmax(ess, T, &elo, &ehi);
    if ((st = fl_ylim(pe, 0, (double)N * 1.4)) != DATAMUNGE_OK) goto done;
    if ((st = fl_set_text(pe, DATAMUNGE_PLOT_TITLE, "Effective sample size")) != DATAMUNGE_OK) goto done;
    if ((st = fl_set_text(pe, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
    if ((st = fl_set_text(pe, DATAMUNGE_PLOT_Y_LABEL, "1 / \xCE\xA3 w\xC2\xB2")) != DATAMUNGE_OK) goto done;
    fl_compact(elo, c1), fl_compact(ehi, c2);
    if (low.size == 0 && !low.failed) {
      st = fl_set(pe, DATAMUNGE_PLOT_SUBTITLE, fl_format("ESS %s to %s of %zu; below N/10 at no step", c1, c2, N));
    } else {
      char* list = NULL;
      if ((st = datamunge_text_take(&low, &list)) != DATAMUNGE_OK) goto done;
      st = fl_set(pe, DATAMUNGE_PLOT_SUBTITLE, fl_format("ESS %s to %s of %zu; below N/10 at step %s", c1, c2, N, list));
      datamunge_free(list);
    }
    if (st != DATAMUNGE_OK) goto done;
  }
  /* 3. Weight histograms of N·w at chosen steps (log10 scale on x). */
  if (o->n_histogram_steps) {
    hsteps = o->histogram_steps, n_hsteps = o->n_histogram_steps;
  } else if (T >= 3) {
    default_steps[0] = 0, default_steps[1] = T / 2, default_steps[2] = T - 1;
    hsteps = default_steps, n_hsteps = 3;
  } else {
    default_steps[0] = 0, default_steps[1] = 1;
    hsteps = default_steps, n_hsteps = T;
  }
  {
    const double blo = -4, bhi = log10((double)N) + 0.05; /* N·w from 1e-4 (and below) to N */
    const double bw = (bhi - blo) / BINS;
    double ymax = 0, count[BINS], sx[2 * BINS], sy[2 * BINS];
    size_t q;
    int b;
    for (q = 0; q < n_hsteps; ++q) {
      const size_t kk = hsteps[q];
      const double* wk;
      if (kk >= T) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_particle_filter: histogram step out of range");
        goto done;
      }
      wk = w + kk * N;
      for (b = 0; b < BINS; ++b) count[b] = 0;
      for (i = 0; i < N; ++i) {
        const double vn = wk[i] * (double)N;
        const double lx = log10(vn < 1e-4 ? 1e-4 : vn);
        const double pos = (lx - blo) / bw;
        const size_t idx = (size_t)(0.0 < pos ? pos : 0.0);
        count[BINS - 1 < idx ? BINS - 1 : idx] += 1;
      }
      for (b = 0; b < BINS; ++b) {
        sx[2 * b] = blo + b * bw, sy[2 * b] = count[b];
        sx[2 * b + 1] = blo + (b + 1) * bw, sy[2 * b + 1] = count[b];
        ymax = ymax < count[b] ? count[b] : ymax;
      }
      if ((st = fl_line_owned(ph, sx, sy, 2 * BINS, fl_format("step %zu", kk + 1), datamunge_plot_class_color(q + 2),
                              1.8)) != DATAMUNGE_OK)
        goto done;
      fl_compact(fl_max(wk, N) * (double)N, c1);
      datamunge_text_appendf(&top, "%sstep %zu %s", top.size ? ", " : "largest N\xC2\xB7w: ", kk + 1, c1);
    }
    if ((st = fl_log_ticks(ph, 1, 1e-4, (double)N)) != DATAMUNGE_OK) goto done;
    if ((st = fl_ylim(ph, 0, ymax * 1.4)) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(ph, DATAMUNGE_PLOT_TITLE, "Scaled weights N\xC2\xB7w")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(ph, DATAMUNGE_PLOT_X_LABEL, "N\xC2\xB7w (log scale; 1 is uniform, below 1e-4 at the left)")) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = fl_set_text(ph, DATAMUNGE_PLOT_Y_LABEL, "particles")) != DATAMUNGE_OK) goto done;
  st = fl_set_buffer(ph, DATAMUNGE_PLOT_SUBTITLE, &top);
done:
  datamunge_text_buffer_free(&low);
  datamunge_text_buffer_free(&top);
  datamunge_free(w);
  datamunge_free(buf);
  datamunge_free(cx);
  datamunge_free(cy);
  return st;
}

/* ------------------------------------------------------------------ comparison */

/** @brief Uses the same positive floor for all logarithmic NEES coordinates. */
static double fl_nees_y(double value, bool logarithmic) {
  return logarithmic ? log10(value < 1e-6 ? 1e-6 : value) : value;
}

datamunge_status datamunge_filter_plot_filter_comparison(datamunge_plot_PlotBuilder* pa, datamunge_plot_PlotBuilder* pb,
                                                        const datamunge_filter_FilterRun* runs, size_t R,
                                                        const double* truth, size_t T, size_t c) {
  static const datamunge_plot_RGB green_band = {22, 163, 74, 0.22}, green = {22, 163, 74, 1.0};
  double *buf = NULL, *t, *le, *bx, *by;
  datamunge_text* names = NULL;
  double lo95, hi95, elo = INFINITY, ehi = -INFINITY;
  size_t inside = 0, r, k;
  datamunge_text_buffer rm = {0}, vals = {0};
  char c1[FV], c2[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (R == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_comparison: no runs");
  if (T == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_comparison: no steps");
  if (T > SIZE_MAX / 2 || R > SIZE_MAX / 2 - T) return fl_oom();
  buf = (double*)fl_alloc(2 * T + 2 * R, sizeof *buf);
  names = (datamunge_text*)fl_alloc(R, sizeof *names);
  if (!buf || !names) {
    st = fl_oom();
    goto done;
  }
  t = buf, le = t + T, bx = le + T, by = bx + R;
  for (k = 0; k < T; ++k) t[k] = (double)(k + 1);
  if ((st = fl_chisq(0.025, (double)T, &lo95)) != DATAMUNGE_OK) goto done;
  lo95 /= (double)T;
  if ((st = fl_chisq(0.975, (double)T, &hi95)) != DATAMUNGE_OK) goto done;
  hi95 /= (double)T;
  for (r = 0; r < R; ++r) {
    const datamunge_filter_FilterRun* run = &runs[r];
    double se = 0, nees = 0;
    if (run->n_states != T) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_comparison: every run needs one state per step");
      goto done;
    }
    for (k = 0; k < T; ++k) {
      const datamunge_filter_KalmanStateView* s = &run->states[k];
      double pcc, e, ae;
      if (c >= s->x.size || c >= s->P.n || c >= s->P.rows[c].size) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_comparison: missing coordinate");
        goto done;
      }
      pcc = fl_at(s->P.rows[c], c);
      if (!(pcc > 0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_filter_comparison: variances must be positive");
        goto done;
      }
      e = fl_at(s->x, c) - truth[k];
      se += e * e, nees += e * e / pcc / (double)T;
      ae = fabs(e);
      le[k] = log10(ae < 1e-12 ? 1e-12 : ae);
      elo = le[k] < elo ? le[k] : elo, ehi = ehi < le[k] ? le[k] : ehi;
    }
    if ((st = datamunge_plot_line(pa, t, T, le, T, run->name, datamunge_plot_class_color(r), 1.8)) != DATAMUNGE_OK)
      goto done;
    datamunge_text_appendf(&rm, "%s", rm.size ? ", " : "RMSE: ");
    fl_append_text(&rm, run->name);
    fl_compact(sqrt(se / (double)T), c1);
    datamunge_text_appendf(&rm, " %s", c1);
    bx[r] = (double)r, by[r] = nees, names[r] = run->name;
    inside += nees >= lo95 && nees <= hi95;
  }
  {
    const double top = ehi < elo + 1e-9 ? elo + 1e-9 : ehi;
    if ((st = fl_log_ticks(pa, 0, pow(10.0, elo), pow(10.0, top))) != DATAMUNGE_OK) goto done;
    if ((st = fl_ylim(pa, elo - 0.05 * (ehi - elo + 1e-9), ehi + 0.4 * (ehi - elo + 1e-9))) != DATAMUNGE_OK) goto done;
  }
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_TITLE, "Absolute error")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_X_LABEL, "step")) != DATAMUNGE_OK) goto done;
  if ((st = fl_set_text(pa, DATAMUNGE_PLOT_Y_LABEL, "|estimate \xE2\x88\x92 truth| (log scale)")) != DATAMUNGE_OK)
    goto done;
  if ((st = fl_set_buffer(pa, DATAMUNGE_PLOT_SUBTITLE, &rm)) != DATAMUNGE_OK) goto done;
  /* NEES on a log scale only when the values span more than a factor of 20 (inconsistent filters). */
  {
    const double bmin = fl_min(by, R), bmax = fl_max(by, R);
    const double vmin = bmin < lo95 ? bmin : lo95, vmax = hi95 < bmax ? bmax : hi95;
    const bool logy = vmax / (vmin < 1e-12 ? 1e-12 : vmin) > 20;
    const double ylo = logy ? fl_nees_y(vmin, logy) : 0, yhi = fl_nees_y(vmax, logy);
    const double left = -0.5, right = (double)R - 0.5, bottom = fl_nees_y(lo95, logy), upper = fl_nees_y(hi95, logy);
    const double lx[2] = {-0.5, (double)R - 0.5}, ly[2] = {fl_nees_y(1.0, logy), fl_nees_y(1.0, logy)};
    if ((st = datamunge_plot_rectangles(pb, &left, 1, &bottom, 1, &right, 1, &upper, 1,
                                        datamunge_text_of("95% range if consistent"), green_band)) != DATAMUNGE_OK)
      goto done;
    if ((st = fl_line(pb, lx, ly, 2, "", green, 1.2)) != DATAMUNGE_OK) goto done;
    for (r = 0; r < R; ++r) {
      const double yv = fl_nees_y(by[r], logy);
      if ((st = fl_points(pb, &bx[r], &yv, 1, "", datamunge_plot_class_color(r), 7.0)) != DATAMUNGE_OK) goto done;
    }
    if ((st = datamunge_plot_x_ticks(pb, bx, R, names, R)) != DATAMUNGE_OK) goto done;
    if ((st = fl_xlim(pb, -0.5, (double)R - 0.5)) != DATAMUNGE_OK) goto done;
    if (logy && (st = fl_log_ticks(pb, 0, vmin, vmax)) != DATAMUNGE_OK) goto done;
    if ((st = fl_ylim(pb, ylo - (logy ? 0.1 * (yhi - ylo) : 0), yhi + 0.35 * (yhi - ylo + 1e-9))) != DATAMUNGE_OK)
      goto done;
    if ((st = fl_set_text(pb, DATAMUNGE_PLOT_TITLE, "Average NEES")) != DATAMUNGE_OK) goto done;
    if ((st = fl_set_text(pb, DATAMUNGE_PLOT_X_LABEL, "filter")) != DATAMUNGE_OK) goto done;
    if ((st = fl_set_text(pb, DATAMUNGE_PLOT_Y_LABEL,
                          logy ? "mean e\xC2\xB2/P (log scale)" : "mean e\xC2\xB2/P")) != DATAMUNGE_OK)
      goto done;
  }
  for (r = 0; r < R; ++r) {
    if (r) datamunge_text_appendf(&vals, ", ");
    fl_append_text(&vals, names[r]);
    fl_compact(by[r], c1);
    datamunge_text_appendf(&vals, " %s", c1);
  }
  fl_compact(lo95, c1), fl_compact(hi95, c2);
  datamunge_text_appendf(&vals, "; %zu of %zu inside %s to %s", inside, R, c1, c2);
  st = fl_set_buffer(pb, DATAMUNGE_PLOT_SUBTITLE, &vals);
done:
  datamunge_text_buffer_free(&rm);
  datamunge_text_buffer_free(&vals);
  datamunge_free(buf);
  datamunge_free(names);
  return st;
}
