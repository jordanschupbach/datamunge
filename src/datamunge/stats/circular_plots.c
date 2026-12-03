/** @file circular_plots.c
 *  @brief Rose diagram and circular density displays (circular_plots.h). I0 is a long double
 *         power series (as in circular.c), replacing std::cyl_bessel_i. */

#include <datamunge/stats/circular_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/stats/circular.h>

#include "detail/model_plot_helpers.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define CR_PI 3.141592653589793238462643383279502884

static const datamunge_plot_RGB cr_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB cr_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB cr_red = DATAMUNGE_STATS_PLOT_RED;
static const datamunge_plot_RGB cr_light = DATAMUNGE_STATS_PLOT_LIGHT;

enum { CR_GRID = 361, CR_CIRCLE = 181 };

static datamunge_status cr_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_circular: out of memory"); }

datamunge_stats_CircularPlotOptions datamunge_stats_CircularPlotOptions_default(void) {
  datamunge_stats_CircularPlotOptions o;
  o.bins = 24;
  o.kernel_concentration = NAN;
  o.confidence = 0.95;
  o.compass = false;
  o.von_mises = true;
  return o;
}

/** @brief I0(x) for 0 <= x < 600 by its power series in long double. */
static double cr_bessel_i0(double x) {
  const long double q = (long double)x * (long double)x / 4;
  long double term = 1, sum = 1;
  int k;
  for (k = 1; k < 4000; ++k) {
    term *= q / ((long double)k * (long double)k);
    sum += term;
    if (term <= sum * LDBL_EPSILON) break;
  }
  return (double)sum;
}

/** @brief exp(-x) I0(x), stable for large x. */
static double cr_i0_scaled(double x) {
  if (x < 600) return cr_bessel_i0(x) * exp(-x);
  return 1 / sqrt(2 * CR_PI * x) * (1 + 1 / (8 * x) + 9 / (128 * x * x));
}

datamunge_status datamunge_stats_circular_kde_concentration(const double* angles, size_t n, double* out) {
  const datamunge_stats_VonMisesFitOptions o = datamunge_stats_VonMisesFitOptions_default();
  datamunge_stats_VonMisesFit fit;
  double k, ratio;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_kde_concentration: need at least 2 angles");
  DATAMUNGE_TRY(datamunge_stats_von_mises_fit(angles, n, &o, &fit));
  k = fit.concentration < 300.0 ? fit.concentration : 300.0;
  if (!(k > 0)) {
    *out = 1e-6;
    return DATAMUNGE_OK;
  }
  ratio = cr_i0_scaled(2 * k) / (cr_i0_scaled(k) * cr_i0_scaled(k));
  *out = pow(3 * (double)n * k * k * ratio / (4 * sqrt(CR_PI)), 0.4);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_circular_kde(const double* angles, size_t n, const double* at, size_t n_at,
                                              double concentration, double* out) {
  double norm;
  size_t i, j;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_kde: no angles");
  if (!(concentration > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_kde: concentration must be positive");
  norm = 2 * CR_PI * (double)n * cr_i0_scaled(concentration);
  for (i = 0; i < n_at; ++i) {
    double s = 0;
    for (j = 0; j < n; ++j) s += exp(concentration * (cos(at[i] - angles[j]) - 1));
    out[i] = s / norm;
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ plot */

static double cr_x(bool compass, double a, double r) { return compass ? r * sin(a) : r * cos(a); }
static double cr_y(bool compass, double a, double r) { return compass ? r * cos(a) : r * sin(a); }

static datamunge_status cr_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status cr_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return cr_nomem();
  st = cr_text(p, f, s);
  datamunge_free(s);
  return st;
}

static datamunge_status cr_circle(datamunge_plot_PlotBuilder* p, double r, datamunge_plot_RGB c, double w) {
  double x[CR_CIRCLE], y[CR_CIRCLE];
  int k;
  for (k = 0; k <= 180; ++k) x[k] = r * cos(2 * CR_PI * k / 180), y[k] = r * sin(2 * CR_PI * k / 180);
  return datamunge_plot_line(p, x, CR_CIRCLE, y, CR_CIRCLE, datamunge_text_of(""), c, w);
}

static datamunge_status cr_frame_labels(datamunge_plot_PlotBuilder* p, bool compass, double r) {
  static const char* const comp[4] = {"N", "E", "S", "W"};
  static const char* const math[4] = {"0", "π/2", "π", "3π/2"};
  int k;
  for (k = 0; k < 4; ++k) {
    const double a = k * CR_PI / 2;
    double x0 = cr_x(compass, a, 0), y0 = cr_y(compass, a, 0), x1 = cr_x(compass, a, r), y1 = cr_y(compass, a, r);
    DATAMUNGE_TRY(datamunge_plot_segments(p, &x0, 1, &y0, 1, &x1, 1, &y1, 1, cr_light, 0.8));
    DATAMUNGE_TRY(datamunge_plot_text(p, cr_x(compass, a, r + 0.13), cr_y(compass, a, r + 0.13) - 0.04,
                                      datamunge_text_of(compass ? comp[k] : math[k]), cr_ink, 12, 0.5));
  }
  return DATAMUNGE_OK;
}

static datamunge_status cr_arrow(datamunge_plot_PlotBuilder* p, bool compass, double m, double r) {
  const double zero = 0, dx = cr_x(compass, m, r), dy = cr_y(compass, m, r);
  return datamunge_plot_arrows(p, &zero, 1, &zero, 1, &dx, 1, &dy, 1, 0.12, cr_blue, 2.4);
}

static datamunge_status cr_mean_marks(datamunge_plot_PlotBuilder* p, bool compass,
                                      const datamunge_stats_CircularSummary* s, double arc_r) {
  if (!isfinite(s->mean_direction)) return DATAMUNGE_OK;
  DATAMUNGE_TRY(cr_arrow(p, compass, s->mean_direction, s->resultant_length));
  if (isfinite(s->lower) && isfinite(s->upper)) {
    double x[61], y[61];
    int k;
    for (k = 0; k <= 60; ++k) {
      const double a = s->lower + (s->upper - s->lower) * k / 60;
      x[k] = cr_x(compass, a, arc_r), y[k] = cr_y(compass, a, arc_r);
    }
    DATAMUNGE_TRY(datamunge_plot_line(p, x, 61, y, 61, datamunge_text_of(""), cr_blue, 4.0));
  }
  return DATAMUNGE_OK;
}

static datamunge_status cr_finish(datamunge_plot_PlotBuilder* p, double lim) {
  datamunge_plot_PlotSettings* s;
  DATAMUNGE_TRY(cr_text(p, DATAMUNGE_PLOT_X_LABEL, ""));
  DATAMUNGE_TRY(cr_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -lim, lim));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, -lim, lim));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  s->hide_axes = true;
  s->show_grid = false;
  return DATAMUNGE_OK;
}

static double cr_deg(double a, bool compass) {
  double d = a * 180 / CR_PI;
  if (compass || d < 0) d = fmod(d + 360, 360);
  return d;
}

static void cr_summary_text(datamunge_text_buffer* b, const datamunge_stats_CircularSummary* s, double conf,
                            bool compass) {
  datamunge_text_appendf(b, "mean %.0f°, R = %.2f", cr_deg(s->mean_direction, compass), s->resultant_length);
  if (isfinite(s->lower) && isfinite(s->upper))
    datamunge_text_appendf(b, "; %.0f%% arc %.0f° to %.0f°", 100 * conf, cr_deg(s->lower, compass),
                           cr_deg(s->upper, compass));
  else
    datamunge_text_appendf(b, "; interval undefined");
}

typedef struct cr_work {
  double* count;
  double* px;
  double* py;
  double grid[CR_GRID];
  double dens[CR_GRID];
  double vm[CR_GRID];
  double x[CR_GRID];
  double y[CR_GRID];
  double x0[CR_GRID / 2];
  double y0[CR_GRID / 2];
  double x1[CR_GRID / 2];
  double y1[CR_GRID / 2];
  int stack[180];
} cr_work;

static datamunge_status cr_rose(datamunge_plot_PlotBuilder* rose, const double* angles, size_t n,
                                const datamunge_stats_CircularPlotOptions* o, const datamunge_stats_CircularSummary* s,
                                cr_work* w) {
  static const datamunge_plot_RGB sector = {148, 163, 184, 0.85};
  const bool f = o->compass;
  const size_t b = o->bins;
  const double width = 2 * CR_PI / (double)b;
  double cmax;
  size_t i, k;
  datamunge_text_buffer buf = {0};
  for (k = 0; k < b; ++k) w->count[k] = 0.0;
  for (i = 0; i < n; ++i) {
    double u = fmod(angles[i], 2 * CR_PI);
    size_t c;
    if (u < 0) u += 2 * CR_PI;
    c = (size_t)(u / width);
    w->count[c < b - 1 ? c : b - 1] += 1;
  }
  cmax = w->count[0];
  for (k = 1; k < b; ++k)
    if (cmax < w->count[k]) cmax = w->count[k];
  DATAMUNGE_TRY(cr_circle(rose, 1.0, cr_light, 1.0));
  for (k = 0; k < b; ++k) {
    double x[14], y[14], r;
    int q;
    if (w->count[k] == 0) continue;
    r = sqrt(w->count[k] / cmax);
    x[0] = 0, y[0] = 0;
    for (q = 0; q <= 12; ++q) {
      const double a = width * ((double)k + q / 12.0);
      x[q + 1] = cr_x(f, a, r), y[q + 1] = cr_y(f, a, r);
    }
    DATAMUNGE_TRY(datamunge_plot_polygon(rose, x, 14, y, 14, sector, true));
  }
  DATAMUNGE_TRY(cr_frame_labels(rose, f, 1.08));
  DATAMUNGE_TRY(cr_mean_marks(rose, f, s, 1.08));
  DATAMUNGE_TRY(cr_text(rose, DATAMUNGE_PLOT_TITLE, "Rose diagram"));
  datamunge_text_appendf(&buf, "%zu sectors, area ∝ count (largest %g); ", b, cmax);
  cr_summary_text(&buf, s, o->confidence, f);
  DATAMUNGE_TRY(cr_set_buffer(rose, DATAMUNGE_PLOT_SUBTITLE, &buf));
  return cr_finish(rose, 1.4);
}

static datamunge_status cr_density(datamunge_plot_PlotBuilder* dp, const double* angles, size_t n,
                                   const datamunge_stats_CircularPlotOptions* o, const datamunge_stats_CircularSummary* s,
                                   cr_work* w) {
  static const datamunge_plot_RGB dot = {17, 24, 39, 0.7};
  const bool f = o->compass;
  datamunge_stats_VonMisesFit fit;
  double nu, dmax;
  size_t i, k, nseg = 0;
  datamunge_text_buffer buf = {0};
  memset(&fit, 0, sizeof fit);
  if (isfinite(o->kernel_concentration))
    nu = o->kernel_concentration;
  else
    DATAMUNGE_TRY(datamunge_stats_circular_kde_concentration(angles, n, &nu));
  for (k = 0; k < CR_GRID; ++k) w->grid[k] = 2 * CR_PI * (int)k / 360;
  DATAMUNGE_TRY(datamunge_stats_circular_kde(angles, n, w->grid, CR_GRID, nu, w->dens));
  if (o->von_mises) {
    const datamunge_stats_VonMisesFitOptions fo = datamunge_stats_VonMisesFitOptions_default();
    DATAMUNGE_TRY(datamunge_stats_von_mises_fit(angles, n, &fo, &fit));
    for (k = 0; k < CR_GRID; ++k)
      w->vm[k] = exp(fit.concentration * (cos(w->grid[k] - fit.mean_direction) - 1)) /
                 (2 * CR_PI * cr_i0_scaled(fit.concentration));
  }
  dmax = w->dens[0];
  for (k = 1; k < CR_GRID; ++k)
    if (dmax < w->dens[k]) dmax = w->dens[k];
  if (o->von_mises)
    for (k = 0; k < CR_GRID; ++k) dmax = dmax < w->vm[k] ? w->vm[k] : dmax;
  DATAMUNGE_TRY(cr_circle(dp, 1.0, cr_ink, 1.2));
  for (k = 0; k < CR_GRID; ++k)
    w->x[k] = cr_x(f, w->grid[k], 1 + w->dens[k] / dmax), w->y[k] = cr_y(f, w->grid[k], 1 + w->dens[k] / dmax);
  datamunge_text_appendf(&buf, "kernel density (ν = %.3g)", nu);
  {
    char* label = NULL;
    datamunge_status st;
    if (datamunge_text_take(&buf, &label) != DATAMUNGE_OK) return cr_nomem();
    st = datamunge_plot_line(dp, w->x, CR_GRID, w->y, CR_GRID, datamunge_text_of(label), cr_ink, 2.0);
    datamunge_free(label);
    DATAMUNGE_TRY(st);
  }
  if (o->von_mises) {
    for (k = 0; k + 1 < CR_GRID; k += 2, ++nseg) {
      w->x0[nseg] = cr_x(f, w->grid[k], 1 + w->vm[k] / dmax), w->y0[nseg] = cr_y(f, w->grid[k], 1 + w->vm[k] / dmax);
      w->x1[nseg] = cr_x(f, w->grid[k + 1], 1 + w->vm[k + 1] / dmax);
      w->y1[nseg] = cr_y(f, w->grid[k + 1], 1 + w->vm[k + 1] / dmax);
    }
    DATAMUNGE_TRY(datamunge_plot_segments(dp, w->x0, nseg, w->y0, nseg, w->x1, nseg, w->y1, nseg, cr_red, 1.8));
  }
  /* Data as dots just inside the circle, stacked inwards when they share a 2-degree cell. */
  memset(w->stack, 0, sizeof w->stack);
  for (i = 0; i < n; ++i) {
    double u = fmod(angles[i], 2 * CR_PI), r;
    size_t cell;
    if (u < 0) u += 2 * CR_PI;
    cell = (size_t)(u / (2 * CR_PI) * 180);
    if (179 < cell) cell = 179;
    r = 0.95 - 0.045 * w->stack[cell]++;
    w->px[i] = cr_x(f, angles[i], r), w->py[i] = cr_y(f, angles[i], r);
  }
  DATAMUNGE_TRY(datamunge_plot_points(dp, w->px, n, w->py, n, datamunge_text_of(""), dot, 3.0));
  DATAMUNGE_TRY(cr_frame_labels(dp, f, 2.08));
  if (isfinite(s->mean_direction)) DATAMUNGE_TRY(cr_arrow(dp, f, s->mean_direction, s->resultant_length));
  DATAMUNGE_TRY(cr_text(dp, DATAMUNGE_PLOT_TITLE, "Circular density"));
  if (!o->von_mises)
    datamunge_text_appendf(&buf, "radius 1 + density / max; n = %zu", n);
  else
    datamunge_text_appendf(&buf, "radius 1 + density / max; red dashed: von Mises κ = %.2f", fit.concentration);
  DATAMUNGE_TRY(cr_set_buffer(dp, DATAMUNGE_PLOT_SUBTITLE, &buf));
  return cr_finish(dp, 2.45);
}

datamunge_status datamunge_stats_plot_circular(datamunge_plot_PlotBuilder* const* panels, const double* angles,
                                               size_t n, const datamunge_stats_CircularPlotOptions* options) {
  const datamunge_stats_CircularPlotOptions o = options ? *options : datamunge_stats_CircularPlotOptions_default();
  datamunge_stats_CircularSummary s;
  cr_work* w;
  datamunge_status st;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_circular: need at least 2 angles");
  if (o.bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_circular: zero bins");
  DATAMUNGE_TRY(datamunge_stats_circular_summary(angles, n, o.confidence, &s));
  w = (cr_work*)datamunge_alloc(sizeof(cr_work));
  if (!w) return cr_nomem();
  w->count = o.bins <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(o.bins * sizeof(double)) : NULL;
  w->px = n <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(n * sizeof(double)) : NULL;
  w->py = n <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(n * sizeof(double)) : NULL;
  if (!w->count || !w->px || !w->py)
    st = cr_nomem();
  else
    st = cr_rose(panels[0], angles, n, &o, &s, w);
  if (st == DATAMUNGE_OK) st = cr_density(panels[1], angles, n, &o, &s, w);
  datamunge_free(w->count);
  datamunge_free(w->px);
  datamunge_free(w->py);
  datamunge_free(w);
  return st;
}
