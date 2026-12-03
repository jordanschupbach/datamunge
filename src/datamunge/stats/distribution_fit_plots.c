/** @file distribution_fit_plots.c
 *  @brief Density, Q-Q, P-P and CDF goodness-of-fit panels (distribution_fit_plots.h). */

#include <datamunge/stats/distribution_fit_plots.h>

#include <datamunge/base/alloc.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static const datamunge_plot_RGB df_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB df_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB df_grey = DATAMUNGE_STATS_PLOT_GREY;
static const datamunge_plot_RGB df_point = {37, 99, 235, 0.6};
static const datamunge_plot_RGB df_bar = {191, 219, 254, 1.0};

enum { DF_GRID = 300 };

static datamunge_status df_nomem(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_distribution_fit: out of memory");
}

static void* df_array(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : size);
}

static datamunge_status df_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status df_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return df_nomem();
  st = df_text(p, f, s);
  datamunge_free(s);
  return st;
}

/** @brief Ascending merge sort of @p n doubles (stable; @p tmp holds n). */
static void df_sort(double* v, double* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, w = lo;
      while (a < mid && b < hi) tmp[w++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[w++] = v[a++];
      while (b < hi) tmp[w++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

/** @brief Workspace of the four panels. */
typedef struct df_work {
  double* x;
  double* tmp;
  double* count;
  double* q;
  double* p;
  double* fx;
  double* sx;
  double* sy;
  double gx[DF_GRID];
  double gy[DF_GRID];
  double cy[DF_GRID];
} df_work;

static datamunge_status df_density(datamunge_plot_PlotBuilder* hist, const datamunge_stats_ContinuousLaw* law,
                                   datamunge_text name, size_t n, size_t bins, df_work* w, double* pad_out) {
  const double nd = (double)n, lo = w->x[0], hi = w->x[n - 1], width = (hi - lo) / (double)bins;
  double top = 0, pad;
  size_t b, i;
  datamunge_text_buffer buf = {0};
  for (b = 0; b < bins; ++b) w->count[b] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t k = (size_t)((w->x[i] - lo) / width);
    w->count[bins - 1 < k ? bins - 1 : k] += 1;
  }
  for (b = 0; b < bins; ++b) {
    const double a = lo + width * (double)b, e = a + width, h = w->count[b] / (nd * width);
    if (h > 0) {
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, h, h};
      DATAMUNGE_TRY(datamunge_plot_polygon(hist, px, 4, py, 4, df_bar, true));
    }
    top = top < h ? h : top;
  }
  pad = 0.1 * (hi - lo);
  *pad_out = pad;
  datamunge_stats_detail_linspace(lo - pad, hi + pad, DF_GRID, w->gx);
  for (i = 0; i < DF_GRID; ++i) {
    double d = 0;
    DATAMUNGE_TRY(law->pdf(w->gx[i], &d, law->user));
    w->gy[i] = isfinite(d) ? d : 0.0;
    if (isfinite(d)) top = top < d ? d : top;
  }
  DATAMUNGE_TRY(datamunge_plot_line(hist, w->gx, DF_GRID, w->gy, DF_GRID, datamunge_text_of(""), df_blue, 2.2));
  DATAMUNGE_TRY(df_text(hist, DATAMUNGE_PLOT_TITLE, "Density"));
  datamunge_text_append(&buf, name);
  datamunge_text_appendf(&buf, " over a histogram of %zu observations", n);
  DATAMUNGE_TRY(df_set_buffer(hist, DATAMUNGE_PLOT_SUBTITLE, &buf));
  DATAMUNGE_TRY(df_text(hist, DATAMUNGE_PLOT_X_LABEL, "x"));
  DATAMUNGE_TRY(df_text(hist, DATAMUNGE_PLOT_Y_LABEL, "Density"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(hist), 0, top * 1.15);
}

static datamunge_status df_panels(datamunge_plot_PlotBuilder* const* panels, const datamunge_stats_ContinuousLaw* law,
                                  datamunge_text name, size_t n, size_t bins, df_work* w) {
  static const double unit[2] = {0, 1};
  const double nd = (double)n;
  datamunge_plot_PlotBuilder *qq = panels[1], *pp = panels[2], *cdf = panels[3];
  double pad = 0, ks = 0, ab[2];
  size_t i;
  datamunge_text_buffer buf = {0};
  datamunge_plot_PlotSettings* s;
  DATAMUNGE_TRY(df_density(panels[0], law, name, n, bins, w, &pad));
  /* Q-Q and P-P. */
  for (i = 0; i < n; ++i) {
    double d1, d2;
    w->p[i] = ((double)i + 0.5) / nd;
    DATAMUNGE_TRY(law->quantile(w->p[i], &w->q[i], law->user));
    DATAMUNGE_TRY(law->cdf(w->x[i], &w->fx[i], law->user));
    d1 = fabs((double)(i + 1) / nd - w->fx[i]);
    d2 = fabs(w->fx[i] - (double)i / nd);
    if (ks < d1) ks = d1;
    if (ks < d2) ks = d2;
  }
  ab[0] = w->x[0] < w->q[0] ? w->x[0] : w->q[0];
  ab[1] = w->q[n - 1] < w->x[n - 1] ? w->x[n - 1] : w->q[n - 1];
  DATAMUNGE_TRY(datamunge_plot_line(qq, ab, 2, ab, 2, datamunge_text_of(""), df_grey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_points(qq, w->q, n, w->x, n, datamunge_text_of(""), df_point, 3.5));
  DATAMUNGE_TRY(df_text(qq, DATAMUNGE_PLOT_TITLE, "Q-Q plot"));
  DATAMUNGE_TRY(df_text(qq, DATAMUNGE_PLOT_SUBTITLE, "tails: departures at the ends"));
  datamunge_text_append(&buf, name);
  datamunge_text_append(&buf, datamunge_text_of(" quantile"));
  DATAMUNGE_TRY(df_set_buffer(qq, DATAMUNGE_PLOT_X_LABEL, &buf));
  DATAMUNGE_TRY(df_text(qq, DATAMUNGE_PLOT_Y_LABEL, "Sample quantile"));
  DATAMUNGE_TRY(datamunge_plot_line(pp, unit, 2, unit, 2, datamunge_text_of(""), df_grey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_points(pp, w->p, n, w->fx, n, datamunge_text_of(""), df_point, 3.5));
  DATAMUNGE_TRY(df_text(pp, DATAMUNGE_PLOT_TITLE, "P-P plot"));
  DATAMUNGE_TRY(df_text(pp, DATAMUNGE_PLOT_SUBTITLE, "centre: departures in the middle"));
  DATAMUNGE_TRY(df_text(pp, DATAMUNGE_PLOT_X_LABEL, "Empirical probability (i - 1/2)/n"));
  DATAMUNGE_TRY(df_text(pp, DATAMUNGE_PLOT_Y_LABEL, "Fitted probability"));
  s = datamunge_plot_settings(pp);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, 0, 1));
  /* ECDF steps against the fitted CDF. */
  w->sx[0] = w->x[0] - pad, w->sy[0] = 0.0;
  for (i = 0; i < n; ++i) {
    w->sx[1 + 2 * i] = w->x[i], w->sy[1 + 2 * i] = (double)i / nd;
    w->sx[2 + 2 * i] = w->x[i], w->sy[2 + 2 * i] = (double)(i + 1) / nd;
  }
  w->sx[2 * n + 1] = w->x[n - 1] + pad, w->sy[2 * n + 1] = 1.0;
  for (i = 0; i < DF_GRID; ++i) DATAMUNGE_TRY(law->cdf(w->gx[i], &w->cy[i], law->user));
  DATAMUNGE_TRY(datamunge_plot_line(cdf, w->sx, 2 * n + 2, w->sy, 2 * n + 2, datamunge_text_of("empirical"), df_ink, 1.4));
  DATAMUNGE_TRY(datamunge_plot_line(cdf, w->gx, DF_GRID, w->cy, DF_GRID, name, df_blue, 2.2));
  DATAMUNGE_TRY(df_text(cdf, DATAMUNGE_PLOT_TITLE, "Distribution functions"));
  datamunge_text_appendf(&buf, "Kolmogorov-Smirnov distance %.3f", ks);
  DATAMUNGE_TRY(df_set_buffer(cdf, DATAMUNGE_PLOT_SUBTITLE, &buf));
  DATAMUNGE_TRY(df_text(cdf, DATAMUNGE_PLOT_X_LABEL, "x"));
  DATAMUNGE_TRY(df_text(cdf, DATAMUNGE_PLOT_Y_LABEL, "Cumulative probability"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(cdf), 0, 1.25);
}

datamunge_status datamunge_stats_plot_distribution_fit(datamunge_plot_PlotBuilder* const* panels, const double* data,
                                                       size_t n, const datamunge_stats_ContinuousLaw* law,
                                                       datamunge_text name, size_t bins) {
  df_work* w;
  size_t i;
  datamunge_status st;
  if (n < 5) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_distribution_fit: need at least 5 observations");
  if (!law || !law->pdf || !law->cdf || !law->quantile)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_distribution_fit: law needs pdf, cdf and quantile");
  for (i = 0; i < n; ++i)
    if (!isfinite(data[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_distribution_fit: observations must be finite");
  if (bins == 0) bins = (size_t)ceil(log2((double)n)) + 1;
  w = (df_work*)datamunge_alloc(sizeof(df_work));
  if (!w) return df_nomem();
  w->x = (double*)df_array(n, sizeof(double));
  w->tmp = (double*)df_array(n, sizeof(double));
  w->count = (double*)df_array(bins, sizeof(double));
  w->q = (double*)df_array(n, sizeof(double));
  w->p = (double*)df_array(n, sizeof(double));
  w->fx = (double*)df_array(n, sizeof(double));
  w->sx = n < SIZE_MAX / 2 - 1 ? (double*)df_array(2 * n + 2, sizeof(double)) : NULL;
  w->sy = n < SIZE_MAX / 2 - 1 ? (double*)df_array(2 * n + 2, sizeof(double)) : NULL;
  if (!w->x || !w->tmp || !w->count || !w->q || !w->p || !w->fx || !w->sx || !w->sy) {
    st = df_nomem();
  } else {
    memcpy(w->x, data, n * sizeof(double));
    df_sort(w->x, w->tmp, n);
    st = df_panels(panels, law, name, n, bins, w);
  }
  datamunge_free(w->x);
  datamunge_free(w->tmp);
  datamunge_free(w->count);
  datamunge_free(w->q);
  datamunge_free(w->p);
  datamunge_free(w->fx);
  datamunge_free(w->sx);
  datamunge_free(w->sy);
  datamunge_free(w);
  return st;
}
