/** @file missing_data_plots.c
 *  @brief Missingness pattern matrix and observed-against-imputed densities
 *         (missing_data_plots.h). */

#include <datamunge/stats/missing_data_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/kernel_density.h>
#include <datamunge/stats/missing_data.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static const datamunge_plot_RGB md_blue = DATAMUNGE_STATS_PLOT_BLUE;

enum { MD_GRID = 300 };

static datamunge_status md_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "missing_data_plots: out of memory"); }

static void* md_array(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : size);
}

static double md_at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

static datamunge_status md_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status md_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return md_nomem();
  st = md_text(p, f, s);
  datamunge_free(s);
  return st;
}

/** @brief Takes a buffer into labels[i] (a view of the string kept in strings[i]). */
static datamunge_status md_take(datamunge_text_buffer* b, char** strings, datamunge_text* labels, size_t i) {
  if (datamunge_text_take(b, &strings[i]) != DATAMUNGE_OK) return md_nomem();
  labels[i] = datamunge_text_of(strings[i]);
  return DATAMUNGE_OK;
}

static void md_free_strings(char** s, size_t n) {
  size_t i;
  if (!s) return;
  for (i = 0; i < n; ++i) datamunge_free(s[i]);
  datamunge_free(s);
}

/* ------------------------------------------------------------------ missingness patterns */

/** @brief Stable merge sort of indices by a "goes before" predicate. */
typedef int (*md_before)(size_t a, size_t b, const void* ctx);

static void md_stable_sort(size_t* o, size_t* tmp, size_t n, md_before before, const void* ctx) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, w = lo;
      while (a < mid && b < hi) tmp[w++] = before(o[b], o[a], ctx) ? o[b++] : o[a++];
      while (a < mid) tmp[w++] = o[a++];
      while (b < hi) tmp[w++] = o[b++];
    }
    memcpy(o, tmp, n * sizeof(size_t));
  }
}

static size_t md_pattern_rows(const datamunge_stats_MissingPatterns* m, size_t g) {
  return m->starts[g + 1] - m->starts[g];
}

static size_t md_pattern_missing(const datamunge_stats_MissingPatterns* m, size_t g) {
  size_t j, c = 0;
  for (j = 0; j < m->cols; ++j) c += !m->observed[g * m->cols + j];
  return c;
}

static int md_pattern_before(size_t a, size_t b, const void* ctx) {
  const datamunge_stats_MissingPatterns* m = (const datamunge_stats_MissingPatterns*)ctx;
  if (md_pattern_rows(m, a) != md_pattern_rows(m, b)) return md_pattern_rows(m, a) > md_pattern_rows(m, b);
  return md_pattern_missing(m, a) < md_pattern_missing(m, b);
}

static int md_count_before(size_t a, size_t b, const void* ctx) {
  const size_t* miss = (const size_t*)ctx;
  return miss[a] < miss[b];
}

typedef struct md_pattern_work {
  size_t* pats;
  size_t* order;
  size_t* miss;
  size_t* tmp;
  double* yt;
  double* xt;
  datamunge_text* yl;
  datamunge_text* xl;
  char** ys;
  char** xs;
} md_pattern_work;

static datamunge_status md_pattern_draw(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 data,
                                        const datamunge_text* names, size_t n_names,
                                        const datamunge_stats_MissingPatterns* pm, md_pattern_work* w) {
  static const datamunge_plot_RGB red = {220, 38, 38, 0.85}, blue = {37, 99, 235, 0.75};
  const size_t p_ = data.cols, n = data.rows, k = pm->count;
  const double kd = (double)k;
  size_t r, c, i, j, complete = 0, cells = 0;
  datamunge_text_buffer b = {0};
  datamunge_plot_PlotSettings* s;
  for (r = 0; r < k; ++r) w->pats[r] = r;
  md_stable_sort(w->pats, w->tmp, k, md_pattern_before, pm);
  if (n_names != 0 && n_names != p_)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_missing_pattern: one name per column");
  for (j = 0; j < p_; ++j) w->miss[j] = 0, w->order[j] = j;
  for (i = 0; i < n; ++i)
    for (j = 0; j < p_; ++j) w->miss[j] += isnan(md_at(data, i, j)) != 0;
  md_stable_sort(w->order, w->tmp, p_, md_count_before, w->miss);
  for (r = 0; r < k; ++r) {
    const size_t g = w->pats[r], rows = md_pattern_rows(pm, g);
    const double y0 = kd - 1 - (double)r;
    size_t nm = 0;
    for (c = 0; c < p_; ++c) {
      const int m = !pm->observed[g * pm->cols + w->order[c]];
      const double x0 = (double)c;
      const double px[4] = {x0 + 0.04, x0 + 0.96, x0 + 0.96, x0 + 0.04};
      const double py[4] = {y0 + 0.06, y0 + 0.06, y0 + 0.94, y0 + 0.94};
      nm += m;
      DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, m ? red : blue, true));
    }
    if (nm == 0) complete = rows;
    cells += nm * rows;
    w->yt[k - 1 - r] = y0 + 0.5;
    datamunge_text_appendf(&b, "%zu rows, %zu missing", rows, nm);
    DATAMUNGE_TRY(md_take(&b, w->ys, w->yl, k - 1 - r));
  }
  for (c = 0; c < p_; ++c) {
    w->xt[c] = (double)c + 0.5;
    if (n_names == 0)
      datamunge_text_appendf(&b, "V%zu", w->order[c] + 1);
    else
      datamunge_text_append(&b, names[w->order[c]]);
    datamunge_text_appendf(&b, " (%zu)", w->miss[w->order[c]]);
    DATAMUNGE_TRY(md_take(&b, w->xs, w->xl, c));
  }
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, w->xt, p_, w->xl, p_));
  DATAMUNGE_TRY(datamunge_plot_y_ticks(p, w->yt, k, w->yl, k));
  s = datamunge_plot_settings(p);
  s->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(s, 150, 24, 72, 72));
  DATAMUNGE_TRY(md_text(p, DATAMUNGE_PLOT_TITLE, "Missingness patterns"));
  datamunge_text_appendf(&b, "%zu patterns; %zu of %zu rows complete; %.1f%% of cells missing", k, complete, n,
                         100.0 * (double)cells / (double)(n * p_));
  DATAMUNGE_TRY(md_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b));
  DATAMUNGE_TRY(md_text(p, DATAMUNGE_PLOT_X_LABEL, "Variable (missing count); blue observed, red missing"));
  DATAMUNGE_TRY(md_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, (double)p_));
  return datamunge_plot_PlotSettings_set_y_limits(s, 0, kd);
}

datamunge_status datamunge_stats_plot_missing_pattern(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 data,
                                                      const datamunge_text* names, size_t n_names) {
  datamunge_stats_MissingPatterns pm;
  md_pattern_work w;
  size_t k, big;
  datamunge_status st;
  memset(&pm, 0, sizeof pm);
  if (data.rows == 0 || data.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_missing_pattern: empty data");
  DATAMUNGE_TRY(datamunge_stats_missing_patterns(data, &pm));
  k = pm.count;
  big = k < data.cols ? data.cols : k;
  w.pats = (size_t*)md_array(k, sizeof(size_t));
  w.order = (size_t*)md_array(data.cols, sizeof(size_t));
  w.miss = (size_t*)md_array(data.cols, sizeof(size_t));
  w.tmp = (size_t*)md_array(big, sizeof(size_t));
  w.yt = (double*)md_array(k, sizeof(double));
  w.xt = (double*)md_array(data.cols, sizeof(double));
  w.yl = (datamunge_text*)md_array(k, sizeof(datamunge_text));
  w.xl = (datamunge_text*)md_array(data.cols, sizeof(datamunge_text));
  w.ys = (char**)md_array(k, sizeof(char*));
  w.xs = (char**)md_array(data.cols, sizeof(char*));
  if (w.ys) memset(w.ys, 0, k * sizeof(char*));
  if (w.xs) memset(w.xs, 0, data.cols * sizeof(char*));
  if (!w.pats || !w.order || !w.miss || !w.tmp || !w.yt || !w.xt || !w.yl || !w.xl || !w.ys || !w.xs)
    st = md_nomem();
  else
    st = md_pattern_draw(p, data, names, n_names, &pm, &w);
  datamunge_free(w.pats);
  datamunge_free(w.order);
  datamunge_free(w.miss);
  datamunge_free(w.tmp);
  datamunge_free(w.yt);
  datamunge_free(w.xt);
  datamunge_free(w.yl);
  datamunge_free(w.xl);
  md_free_strings(w.ys, w.ys ? k : 0);
  md_free_strings(w.xs, w.xs ? data.cols : 0);
  datamunge_stats_MissingPatterns_clear(&pm);
  return st;
}

/* ------------------------------------------------------------------ imputed distributions */

static void md_sort(double* v, double* tmp, size_t n) {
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

static double md_quantile(const double* v, size_t size, double p) {
  const double h = ((double)size - 1) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = size - 1 < lo + 1 ? size - 1 : lo + 1;
  return v[lo] + (h - (double)lo) * (v[hi] - v[lo]);
}

/** @brief Silverman's rule; @p sorted (n values) receives a sorted copy. */
static double md_silverman(const double* v, size_t size, double* sorted, double* tmp) {
  const double n = (double)size;
  double m = 0, ss = 0, sd, s, iqr;
  size_t i;
  for (i = 0; i < size; ++i) m += v[i] / n;
  for (i = 0; i < size; ++i) ss += (v[i] - m) * (v[i] - m);
  sd = sqrt(ss / (1.0 < n - 1 ? n - 1 : 1.0));
  memcpy(sorted, v, size * sizeof(double));
  md_sort(sorted, tmp, size);
  iqr = (md_quantile(sorted, size, 0.75) - md_quantile(sorted, size, 0.25)) / 1.34;
  s = iqr < sd ? iqr : sd;
  if (!(s > 0)) s = sd > 0 ? sd : 1.0;
  return 0.9 * s * pow(n, -0.2);
}

static double md_min(const double* v, size_t n) {
  size_t i, s = 0;
  for (i = 1; i < n; ++i)
    if (v[i] < v[s]) s = i;
  return v[s];
}

static double md_max(const double* v, size_t n) {
  size_t i, l = 0;
  for (i = 1; i < n; ++i)
    if (v[l] < v[i]) l = i;
  return v[l];
}

/** @brief Kernel density of @p v (n values) over the grid into @p y, updating @p ymax. */
static datamunge_status md_curve(const double* v, size_t n, const double* grid, double lo, double hi, double* y,
                                 double* ymax, double* sorted, double* tmp) {
  const double bw = n > 1 ? md_silverman(v, n, sorted, tmp) : 0.1 * (hi - lo + 1);
  size_t g;
  DATAMUNGE_TRY(datamunge_stats_gaussian_kde_check(v, n, bw, NULL));
  for (g = 0; g < MD_GRID; ++g) {
    DATAMUNGE_TRY(datamunge_stats_gaussian_kde_density(v, n, bw, NULL, grid[g], &y[g]));
    *ymax = *ymax < y[g] ? y[g] : *ymax;
  }
  return DATAMUNGE_OK;
}

typedef struct md_imp_work {
  double* obs;
  size_t* rows;
  double* imp; /* m x nrows values */
  double* sorted;
  double* tmp;
  double* strip;
  double grid[MD_GRID];
  double y[MD_GRID];
} md_imp_work;

static datamunge_status md_imputed_draw(datamunge_plot_PlotBuilder* p, size_t m, size_t nobs, size_t nr,
                                        size_t column, datamunge_text name, md_imp_work* w) {
  static const datamunge_plot_RGB imp_line = {220, 38, 38, 0.6}, obs_dot = {37, 99, 235, 0.35},
                                  imp_dot = {220, 38, 38, 0.35};
  double lo = md_min(w->obs, nobs), hi = md_max(w->obs, nobs), pad, ymax = 0, imp_mean = 0, obs_mean = 0;
  size_t d, i, below = 0;
  datamunge_text_buffer b = {0}, nmb = {0};
  datamunge_text nm;
  datamunge_plot_PlotSettings* s;
  datamunge_status st;
  for (d = 0; d < m; ++d) {
    const double mn = md_min(w->imp + d * nr, nr), mx = md_max(w->imp + d * nr, nr);
    lo = mn < lo ? mn : lo;
    hi = hi < mx ? mx : hi;
  }
  pad = 0.08 * (hi - lo);
  datamunge_stats_detail_linspace(lo - pad, hi + pad, MD_GRID, w->grid);
  for (d = 0; d < m; ++d) {
    const double* v = w->imp + d * nr;
    DATAMUNGE_TRY(md_curve(v, nr, w->grid, lo, hi, w->y, &ymax, w->sorted, w->tmp));
    DATAMUNGE_TRY(datamunge_plot_line(p, w->grid, MD_GRID, w->y, MD_GRID,
                                      datamunge_text_of(d == 0 ? "imputed (one curve per dataset)" : ""), imp_line,
                                      1.3));
    for (i = 0; i < nr; ++i) {
      imp_mean += v[i] / (double)(nr * m);
      below += v[i] < md_min(w->obs, nobs);
    }
  }
  for (i = 0; i < nobs; ++i) obs_mean += w->obs[i] / (double)nobs;
  DATAMUNGE_TRY(md_curve(w->obs, nobs, w->grid, lo, hi, w->y, &ymax, w->sorted, w->tmp));
  DATAMUNGE_TRY(datamunge_plot_line(p, w->grid, MD_GRID, w->y, MD_GRID, datamunge_text_of("observed"), md_blue, 2.6));
  for (i = 0; i < nobs; ++i) w->strip[i] = -0.06 * ymax;
  DATAMUNGE_TRY(datamunge_plot_points(p, w->obs, nobs, w->strip, nobs, datamunge_text_of(""), obs_dot, 2.5));
  for (i = 0; i < nr; ++i) w->strip[i] = -0.13 * ymax;
  DATAMUNGE_TRY(datamunge_plot_points(p, w->imp, nr, w->strip, nr, datamunge_text_of(""), imp_dot, 2.5));
  if (name.size == 0)
    datamunge_text_appendf(&nmb, "column %zu", column + 1);
  else
    datamunge_text_append(&nmb, name);
  if (nmb.failed) {
    datamunge_text_buffer_free(&nmb);
    return md_nomem();
  }
  nm = datamunge_text_n(nmb.data ? nmb.data : "", nmb.size);
  datamunge_text_append(&b, datamunge_text_of("Observed and imputed "));
  datamunge_text_append(&b, nm);
  st = md_set_buffer(p, DATAMUNGE_PLOT_TITLE, &b);
  if (st == DATAMUNGE_OK) {
    datamunge_text_appendf(&b, "means: observed %.3g, imputed %.3g (%zu × %zu)", obs_mean, imp_mean, nr, m);
    if (below > 0) datamunge_text_appendf(&b, "; %zu below observed min", below);
    st = md_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b);
  }
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, nm);
  datamunge_text_buffer_free(&nmb);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(md_text(p, DATAMUNGE_PLOT_Y_LABEL, "Density"));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, lo - pad, hi + pad));
  return datamunge_plot_PlotSettings_set_y_limits(s, -0.18 * ymax, 1.3 * ymax);
}

datamunge_status datamunge_stats_plot_imputed_distributions(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 data,
                                                            const datamunge_cmat_f64* completed, size_t m,
                                                            size_t column, datamunge_text name) {
  md_imp_work* w;
  size_t i, d, nobs = 0, nr = 0, n = data.rows;
  datamunge_status st = DATAMUNGE_OK;
  if (column >= data.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_imputed_distributions: column out of range");
  w = (md_imp_work*)datamunge_alloc(sizeof(md_imp_work));
  if (!w) return md_nomem();
  w->obs = (double*)md_array(n, sizeof(double));
  w->rows = (size_t*)md_array(n, sizeof(size_t));
  w->sorted = (double*)md_array(n, sizeof(double));
  w->tmp = (double*)md_array(n, sizeof(double));
  w->strip = (double*)md_array(n, sizeof(double));
  w->imp = NULL;
  if (!w->obs || !w->rows || !w->sorted || !w->tmp || !w->strip) st = md_nomem();
  if (st == DATAMUNGE_OK) {
    for (i = 0; i < n; ++i) {
      const double v = md_at(data, i, column);
      if (isnan(v))
        w->rows[nr++] = i;
      else
        w->obs[nobs++] = v;
    }
    if (nr == 0)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_imputed_distributions: the column has no missing values");
    else if (nobs < 2)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_imputed_distributions: need at least 2 observed values");
    else if (m == 0)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_imputed_distributions: no completed datasets");
  }
  if (st == DATAMUNGE_OK) {
    w->imp = (double*)md_array(m, nr * sizeof(double));
    if (!w->imp) st = md_nomem();
  }
  for (d = 0; st == DATAMUNGE_OK && d < m; ++d) {
    if (completed[d].rows != data.rows || completed[d].cols != data.cols)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_imputed_distributions: completed data of the wrong shape");
    else
      for (i = 0; i < nr; ++i) w->imp[d * nr + i] = md_at(completed[d], w->rows[i], column);
  }
  if (st == DATAMUNGE_OK) st = md_imputed_draw(p, m, nobs, nr, column, name, w);
  datamunge_free(w->obs);
  datamunge_free(w->rows);
  datamunge_free(w->sorted);
  datamunge_free(w->tmp);
  datamunge_free(w->strip);
  datamunge_free(w->imp);
  datamunge_free(w);
  return st;
}
