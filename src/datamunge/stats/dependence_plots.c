/** @file dependence_plots.c
 *  @brief Correlation heatmap, partial-correlation network and distance-correlation matrix
 *         (dependence_plots.h). */

#include <datamunge/stats/dependence_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/distance_correlation.h>
#include <datamunge/stats/partial_correlation.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define DP_PI 3.141592653589793238462643383279502884

static const datamunge_plot_RGB dp_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB dp_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB dp_red = DATAMUNGE_STATS_PLOT_RED;
static const datamunge_plot_RGB dp_white = {255, 255, 255, 1.0};

static datamunge_status dp_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "dependence_plots: out of memory"); }

static void* dp_array(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : size);
}

static double dp_at(const datamunge_cvec_f64* v, size_t i) { return v->data[(ptrdiff_t)i * v->stride]; }

static datamunge_status dp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status dp_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return dp_nomem();
  st = dp_text(p, f, s);
  datamunge_free(s);
  return st;
}

static datamunge_status dp_label_buffer(datamunge_plot_PlotBuilder* p, double x, double y, datamunge_text_buffer* b,
                                        datamunge_plot_RGB color, double size) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return dp_nomem();
  st = datamunge_plot_text(p, x, y, datamunge_text_of(s), color, size, 0.5);
  datamunge_free(s);
  return st;
}

/** @brief Names (given, or "X1", ...) after the shared column checks. */
typedef struct dp_names {
  datamunge_text* names;
  char* storage;
} dp_names;

static void dp_names_free(dp_names* n) {
  datamunge_free(n->names);
  datamunge_free(n->storage);
  n->names = NULL;
  n->storage = NULL;
}

static datamunge_status dp_check_columns(const datamunge_cvec_f64* c, size_t k, const datamunge_text* names,
                                         size_t n_names, size_t min_n, const char* who, dp_names* out) {
  size_t n, i, t;
  out->names = NULL;
  out->storage = NULL;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least 2 variables", who);
  n = c[0].size;
  if (n < min_n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least %zu observations", who, min_n);
  for (i = 0; i < k; ++i) {
    bool constant = true;
    if (c[i].size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: variables must have equal lengths", who);
    for (t = 0; t < n && constant; ++t) constant = dp_at(&c[i], t) == dp_at(&c[i], 0);
    if (constant) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: constant variable", who);
  }
  if (n_names != 0 && n_names != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one name per variable", who);
  out->names = (datamunge_text*)dp_array(k, sizeof(datamunge_text));
  if (!out->names) return dp_nomem();
  if (n_names != 0) {
    for (i = 0; i < k; ++i) out->names[i] = names[i];
  } else {
    size_t used = 0;
    out->storage = (char*)dp_array(k, 24);
    if (!out->storage) {
      dp_names_free(out);
      return dp_nomem();
    }
    for (i = 0; i < k; ++i) {
      const int len = datamunge_text_snprintf(out->storage + used, 24, "X%zu", i + 1);
      out->names[i] = datamunge_text_n(out->storage + used, (size_t)len);
      used += (size_t)len + 1;
    }
  }
  return DATAMUNGE_OK;
}

static double dp_pearson(const datamunge_cvec_f64* x, const datamunge_cvec_f64* y) {
  const double n = (double)x->size;
  double mx = 0, my = 0, sxy = 0, sxx = 0, syy = 0;
  size_t i;
  for (i = 0; i < x->size; ++i) mx += dp_at(x, i) / n, my += dp_at(y, i) / n;
  for (i = 0; i < x->size; ++i) {
    const double dx = dp_at(x, i) - mx, dy = dp_at(y, i) - my;
    sxy += dx * dy, sxx += dx * dx, syy += dy * dy;
  }
  return sxy / sqrt(sxx * syy);
}

static datamunge_plot_RGB dp_blend(datamunge_plot_RGB base, double s) {
  datamunge_plot_RGB c;
  c.r = (uint8_t)(255 + s * (base.r - 255.0));
  c.g = (uint8_t)(255 + s * (base.g - 255.0));
  c.b = (uint8_t)(255 + s * (base.b - 255.0));
  c.alpha = 1.0;
  return c;
}

static datamunge_status dp_cell(datamunge_plot_PlotBuilder* p, double x0, double y0, datamunge_plot_RGB fill) {
  const double x[4] = {x0, x0 + 1, x0 + 1, x0}, y[4] = {y0, y0, y0 + 1, y0 + 1};
  return datamunge_plot_polygon(p, x, 4, y, 4, fill, true);
}

/** @brief Grid frame: variable names on the diagonal, no axes. */
static datamunge_status dp_grid_frame(datamunge_plot_PlotBuilder* p, const datamunge_text* names, size_t k) {
  static const datamunge_plot_RGB diag = {241, 245, 249, 1.0};
  const double kd = (double)k;
  datamunge_plot_PlotSettings* s;
  size_t i;
  for (i = 0; i < k; ++i) {
    const double x0 = (double)i, y0 = kd - 1 - (double)i;
    DATAMUNGE_TRY(dp_cell(p, x0, y0, diag));
    DATAMUNGE_TRY(datamunge_plot_text(p, x0 + 0.5, y0 + 0.45, names[i], dp_ink, 12, 0.5));
  }
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_X_LABEL, ""));
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, kd));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, 0, kd));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  s->hide_axes = true;
  s->show_grid = false;
  return DATAMUNGE_OK;
}

/** @brief Holm-adjusted p-values (stable order of the p-values). */
static datamunge_status dp_holm(const double* p, size_t m, double* out) {
  size_t *o, *tmp, width, i;
  double run = 0;
  o = (size_t*)dp_array(m, sizeof(size_t));
  tmp = (size_t*)dp_array(m, sizeof(size_t));
  if (!o || !tmp) {
    datamunge_free(o);
    datamunge_free(tmp);
    return dp_nomem();
  }
  for (i = 0; i < m; ++i) o[i] = i;
  /* Bottom-up merge sort by p (ties keep index order). */
  for (width = 1; width < m; width *= 2) {
    size_t lo;
    for (lo = 0; lo < m; lo += 2 * width) {
      const size_t mid = lo + width < m ? lo + width : m, hi = lo + 2 * width < m ? lo + 2 * width : m;
      size_t a = lo, b = mid, w = lo;
      while (a < mid && b < hi) tmp[w++] = p[o[b]] < p[o[a]] ? o[b++] : o[a++];
      while (a < mid) tmp[w++] = o[a++];
      while (b < hi) tmp[w++] = o[b++];
    }
    memcpy(o, tmp, m * sizeof(size_t));
  }
  for (i = 0; i < m; ++i) {
    const double v = (double)(m - i) * p[o[i]], c = v < 1.0 ? v : 1.0;
    run = run < c ? c : run;
    out[o[i]] = run;
  }
  datamunge_free(o);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

static datamunge_status dp_correlation(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* columns, size_t k,
                                       const datamunge_text* nm, double confidence) {
  const size_t n = columns[0].size;
  double z = 0, se;
  size_t excl = 0, pairs = 0, i, j;
  datamunge_text_buffer b = {0};
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z));
  se = 1 / sqrt((double)n - 3);
  for (i = 0; i < k; ++i)
    for (j = 0; j < i; ++j) {
      const double r = dp_pearson(&columns[i], &columns[j]);
      const double lo = tanh(atanh(r) - z * se), hi = tanh(atanh(r) + z * se);
      const bool sig = lo > 0 || hi < 0;
      double s, x0, y0;
      datamunge_plot_RGB ink;
      excl += sig, ++pairs;
      s = fabs(r) * (sig ? 0.9 : 0.35);
      x0 = (double)j, y0 = (double)(k - 1 - i);
      DATAMUNGE_TRY(dp_cell(p, x0, y0, dp_blend(r >= 0 ? dp_blue : dp_red, s)));
      ink = s > 0.55 ? dp_white : dp_ink;
      datamunge_text_appendf(&b, "%.2f", r);
      DATAMUNGE_TRY(dp_label_buffer(p, x0 + 0.5, y0 + 0.58, &b, ink, 13));
      datamunge_text_appendf(&b, "[%.2f, %.2f]", lo, hi);
      DATAMUNGE_TRY(dp_label_buffer(p, x0 + 0.5, y0 + 0.3, &b, ink, 9));
    }
  DATAMUNGE_TRY(dp_grid_frame(p, nm, k));
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_TITLE, "Correlation matrix"));
  datamunge_text_appendf(&b, "Pearson r with %.0f%% Fisher-z intervals; %zu of %zu exclude 0 (unadjusted); n = %zu",
                         100 * confidence, excl, pairs, n);
  return dp_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b);
}

datamunge_status datamunge_stats_plot_correlation_matrix(datamunge_plot_PlotBuilder* p,
                                                         const datamunge_cvec_f64* columns, size_t k,
                                                         const datamunge_text* names, size_t n_names,
                                                         double confidence) {
  dp_names nm;
  datamunge_status st;
  DATAMUNGE_TRY(dp_check_columns(columns, k, names, n_names, 4, "plot_correlation_matrix", &nm));
  if (!(confidence > 0 && confidence < 1))
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_correlation_matrix: confidence must lie in (0, 1)");
  else
    st = dp_correlation(p, columns, k, nm.names, confidence);
  dp_names_free(&nm);
  return st;
}

/** @brief Workspace of the partial-correlation network. */
typedef struct dp_network {
  double* cov;
  double* mean;
  double* partial;
  double* partial_p;
  double* semi;
  double* semi_p;
  double* pv;
  double* adj;
  double* x;
  double* y;
} dp_network;

static datamunge_status dp_network_draw(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* columns, size_t k,
                                        const datamunge_text* nm, double alpha, dp_network* w) {
  static const datamunge_plot_RGB node = {241, 245, 249, 1.0};
  const size_t n = columns[0].size, npairs = k * (k - 1) / 2;
  size_t a, bb, t, i, j, e, edges = 0;
  datamunge_text_buffer buf = {0};
  datamunge_plot_PlotSettings* s;
  for (a = 0; a < k; ++a) w->mean[a] = 0.0;
  for (a = 0; a < k; ++a)
    for (t = 0; t < n; ++t) w->mean[a] += dp_at(&columns[a], t) / (double)n;
  for (a = 0; a < k; ++a)
    for (bb = 0; bb < k; ++bb) {
      double sum = 0;
      for (t = 0; t < n; ++t) sum += (dp_at(&columns[a], t) - w->mean[a]) * (dp_at(&columns[bb], t) - w->mean[bb]);
      w->cov[a * k + bb] = sum / (double)(n - 1);
    }
  {
    const datamunge_mat_f64 pm = datamunge_mat_f64_of(w->partial, k, k), ppm = datamunge_mat_f64_of(w->partial_p, k, k),
                            sm = datamunge_mat_f64_of(w->semi, k, k), spm = datamunge_mat_f64_of(w->semi_p, k, k);
    DATAMUNGE_TRY(
        datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64_of(w->cov, k, k), n, pm, ppm, sm, spm));
  }
  e = 0;
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j) w->pv[e++] = w->partial_p[i * k + j];
  DATAMUNGE_TRY(dp_holm(w->pv, npairs, w->adj));
  for (i = 0; i < k; ++i) {
    const double ang = DP_PI / 2 - 2 * DP_PI * (double)i / (double)k;
    w->x[i] = cos(ang), w->y[i] = sin(ang);
  }
  e = 0;
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j, ++e) {
      double r;
      if (w->adj[e] >= alpha) continue;
      r = w->partial[i * k + j];
      DATAMUNGE_TRY(datamunge_plot_segments(p, &w->x[i], 1, &w->y[i], 1, &w->x[j], 1, &w->y[j], 1,
                                            r >= 0 ? dp_blue : dp_red, 1.0 + 12.0 * fabs(r)));
      ++edges;
    }
  e = 0;
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j, ++e) {
      double dx, dy, len;
      if (w->adj[e] >= alpha) continue;
      dx = w->x[j] - w->x[i], dy = w->y[j] - w->y[i], len = hypot(dx, dy);
      datamunge_text_appendf(&buf, "%.2f", w->partial[i * k + j]);
      DATAMUNGE_TRY(dp_label_buffer(p, w->x[i] + 0.42 * dx - 0.12 * dy / len,
                                    w->y[i] + 0.42 * dy + 0.12 * dx / len - 0.03, &buf, dp_ink, 11));
    }
  for (i = 0; i < k; ++i) {
    DATAMUNGE_TRY(datamunge_plot_points(p, &w->x[i], 1, &w->y[i], 1, datamunge_text_of(""), node, 20));
    DATAMUNGE_TRY(datamunge_plot_text(p, w->x[i], w->y[i] - 0.03, nm[i], dp_ink, 12, 0.5));
  }
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_TITLE, "Partial-correlation network"));
  datamunge_text_appendf(&buf, "edges: Holm-adjusted p < %g for r given all others; %zu of %zu pairs", alpha, edges,
                         npairs);
  DATAMUNGE_TRY(dp_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &buf));
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_X_LABEL, ""));
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -1.35, 1.35));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, -1.3, 1.3));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  s->hide_axes = true;
  s->show_grid = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_partial_correlation_network(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_cvec_f64* columns, size_t k,
                                                                  const datamunge_text* names, size_t n_names,
                                                                  double alpha) {
  dp_names nm;
  dp_network w;
  size_t kk, npairs;
  datamunge_status st;
  DATAMUNGE_TRY(dp_check_columns(columns, k, names, n_names, 4, "plot_partial_correlation_network", &nm));
  if (!(alpha > 0 && alpha < 1)) {
    dp_names_free(&nm);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_partial_correlation_network: alpha must lie in (0, 1)");
  }
  if (columns[0].size <= k) {
    dp_names_free(&nm);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_partial_correlation_network: need more observations than variables");
  }
  /* k < n, and n values exist, so k * k cannot overflow in practice; check anyway. */
  kk = k <= SIZE_MAX / k ? k * k : SIZE_MAX;
  npairs = k * (k - 1) / 2;
  w.cov = (double*)dp_array(kk, sizeof(double));
  w.mean = (double*)dp_array(k, sizeof(double));
  w.partial = (double*)dp_array(kk, sizeof(double));
  w.partial_p = (double*)dp_array(kk, sizeof(double));
  w.semi = (double*)dp_array(kk, sizeof(double));
  w.semi_p = (double*)dp_array(kk, sizeof(double));
  w.pv = (double*)dp_array(npairs, sizeof(double));
  w.adj = (double*)dp_array(npairs, sizeof(double));
  w.x = (double*)dp_array(k, sizeof(double));
  w.y = (double*)dp_array(k, sizeof(double));
  if (kk == SIZE_MAX || !w.cov || !w.mean || !w.partial || !w.partial_p || !w.semi || !w.semi_p || !w.pv || !w.adj ||
      !w.x || !w.y)
    st = dp_nomem();
  else
    st = dp_network_draw(p, columns, k, nm.names, alpha, &w);
  datamunge_free(w.cov);
  datamunge_free(w.mean);
  datamunge_free(w.partial);
  datamunge_free(w.partial_p);
  datamunge_free(w.semi);
  datamunge_free(w.semi_p);
  datamunge_free(w.pv);
  datamunge_free(w.adj);
  datamunge_free(w.x);
  datamunge_free(w.y);
  dp_names_free(&nm);
  return st;
}

/** @brief One lower-triangle cell of the distance-correlation matrix. */
typedef struct dp_dcell {
  size_t i, j;
  double dcor, r, p;
} dp_dcell;

static datamunge_status dp_distance(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* columns, size_t k,
                                    const datamunge_text* nm, double alpha, dp_dcell* cells, double* pv,
                                    double* adj) {
  static const datamunge_plot_RGB teal = {8, 145, 178, 1.0}, grey = {71, 85, 105, 1.0};
  const datamunge_stats_DistanceCorrelationOptions o = {1.0, 0, 1};
  size_t i, j, c, m = 0;
  datamunge_text_buffer b = {0};
  for (i = 0; i < k; ++i)
    for (j = 0; j < i; ++j) {
      datamunge_stats_DistanceCorrelation d;
      const datamunge_cmat_f64 x = {columns[i].data, columns[i].size, 1, columns[i].stride, 1};
      const datamunge_cmat_f64 y = {columns[j].data, columns[j].size, 1, columns[j].stride, 1};
      DATAMUNGE_TRY(datamunge_stats_distance_correlation(x, y, &o, &d));
      cells[m].i = i, cells[m].j = j, cells[m].dcor = d.dcor;
      cells[m].r = fabs(dp_pearson(&columns[i], &columns[j]));
      cells[m].p = d.t_p_value;
      pv[m] = d.t_p_value;
      ++m;
    }
  DATAMUNGE_TRY(dp_holm(pv, m, adj));
  for (c = 0; c < m; ++c) {
    const dp_dcell* e = &cells[c];
    double x0 = (double)e->j, y0 = (double)(k - 1 - e->i);
    DATAMUNGE_TRY(dp_cell(p, x0, y0, dp_blend(teal, 0.9 * e->dcor)));
    datamunge_text_appendf(&b, "%.2f%s", e->dcor, adj[c] < alpha ? "*" : "");
    DATAMUNGE_TRY(dp_label_buffer(p, x0 + 0.5, y0 + 0.42, &b, e->dcor > 0.6 ? dp_white : dp_ink, 13));
    x0 = (double)e->i, y0 = (double)(k - 1 - e->j);
    DATAMUNGE_TRY(dp_cell(p, x0, y0, dp_blend(grey, 0.9 * e->r)));
    datamunge_text_appendf(&b, "%.2f", e->r);
    DATAMUNGE_TRY(dp_label_buffer(p, x0 + 0.5, y0 + 0.42, &b, e->r > 0.6 ? dp_white : dp_ink, 13));
  }
  DATAMUNGE_TRY(dp_grid_frame(p, nm, k));
  DATAMUNGE_TRY(dp_text(p, DATAMUNGE_PLOT_TITLE, "Distance correlation"));
  datamunge_text_appendf(&b, "lower: distance correlation (* Holm p < %g); upper: |Pearson r|", alpha);
  return dp_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b);
}

datamunge_status datamunge_stats_plot_distance_correlation_matrix(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_cvec_f64* columns, size_t k,
                                                                  const datamunge_text* names, size_t n_names,
                                                                  double alpha) {
  dp_names nm;
  dp_dcell* cells;
  double *pv, *adj;
  size_t m;
  datamunge_status st;
  DATAMUNGE_TRY(dp_check_columns(columns, k, names, n_names, 4, "plot_distance_correlation_matrix", &nm));
  if (!(alpha > 0 && alpha < 1)) {
    dp_names_free(&nm);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_distance_correlation_matrix: alpha must lie in (0, 1)");
  }
  m = k <= SIZE_MAX / k ? k * (k - 1) / 2 : SIZE_MAX;
  cells = (dp_dcell*)dp_array(m, sizeof(dp_dcell));
  pv = (double*)dp_array(m, sizeof(double));
  adj = (double*)dp_array(m, sizeof(double));
  st = cells && pv && adj ? dp_distance(p, columns, k, nm.names, alpha, cells, pv, adj) : dp_nomem();
  datamunge_free(cells);
  datamunge_free(pv);
  datamunge_free(adj);
  dp_names_free(&nm);
  return st;
}
