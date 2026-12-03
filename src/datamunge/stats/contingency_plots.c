/** @file contingency_plots.c
 *  @brief Mosaic, association and fourfold displays (contingency_plots.h). */

#include <datamunge/stats/contingency_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define CP_PI 3.141592653589793238462643383279502884

static const datamunge_plot_RGB cp_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB cp_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB cp_red = DATAMUNGE_STATS_PLOT_RED;
static const datamunge_plot_RGB cp_grey = DATAMUNGE_STATS_PLOT_GREY;

static datamunge_status cp_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "contingency_plots: out of memory"); }

/** @brief Array of @p n elements of @p size bytes (NULL on overflow or failure; n = 0 gives one). */
static void* cp_array(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : size);
}

/** @brief Sets a text field from a NUL-terminated string. */
static datamunge_status cp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

/** @brief Hands over a finished buffer as a text field. */
static datamunge_status cp_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return cp_nomem();
  st = cp_text(p, f, s);
  datamunge_free(s);
  return st;
}

/** @brief Text layer from a finished buffer. */
static datamunge_status cp_label_buffer(datamunge_plot_PlotBuilder* p, double x, double y, datamunge_text_buffer* b,
                                        datamunge_plot_RGB color, double size) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return cp_nomem();
  st = datamunge_plot_text(p, x, y, datamunge_text_of(s), color, size, 0.5);
  datamunge_free(s);
  return st;
}

/** @brief Filled rectangle as a polygon. */
static datamunge_status cp_rect(datamunge_plot_PlotBuilder* p, double x0, double y0, double x1, double y1,
                                datamunge_plot_RGB fill) {
  const double x[4] = {x0, x1, x1, x0}, y[4] = {y0, y0, y1, y1};
  return datamunge_plot_polygon(p, x, 4, y, 4, fill, true);
}

static datamunge_plot_RGB cp_rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

/** @brief Friendly's residual shading. */
static datamunge_plot_RGB cp_shade(double r) {
  const double a = fabs(r);
  if (a < 2) return cp_rgb(226, 232, 240, 1.0);
  if (r > 0) return a >= 4 ? cp_rgb(37, 99, 235, 1.0) : cp_rgb(147, 179, 245, 1.0);
  return a >= 4 ? cp_rgb(220, 38, 38, 1.0) : cp_rgb(241, 157, 157, 1.0);
}

/** @brief Row and column margins and the total of a validated table. */
typedef struct cp_margins {
  double* row;
  double* col;
  double n;
} cp_margins;

static void cp_margins_free(cp_margins* m) {
  datamunge_free(m->row);
  datamunge_free(m->col);
  m->row = m->col = NULL;
}

static datamunge_status cp_margins_of(const double* t, size_t size, size_t r, size_t c, const char* who,
                                      cp_margins* m) {
  size_t i, j;
  m->row = m->col = NULL;
  m->n = 0;
  if (r == 0 || c == 0 || size != r * c)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: table size must be nrows × ncols", who);
  m->row = (double*)cp_array(r, sizeof(double));
  m->col = (double*)cp_array(c, sizeof(double));
  if (!m->row || !m->col) {
    cp_margins_free(m);
    return cp_nomem();
  }
  for (i = 0; i < r; ++i) m->row[i] = 0.0;
  for (j = 0; j < c; ++j) m->col[j] = 0.0;
  for (i = 0; i < r; ++i)
    for (j = 0; j < c; ++j) {
      const double v = t[i * c + j];
      if (!(v >= 0) || !isfinite(v)) {
        cp_margins_free(m);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: counts must be nonnegative", who);
      }
      m->row[i] += v, m->col[j] += v, m->n += v;
    }
  if (!(m->n > 0)) {
    cp_margins_free(m);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: empty table", who);
  }
  return DATAMUNGE_OK;
}

/** @brief Category names: the given ones, or "<prefix>1", ... (k of them). @p storage owns the
 *         generated text and @p *out the array; free both. */
static datamunge_status cp_names(const datamunge_text* names, size_t nnames, size_t k, const char* prefix,
                                 const char* who, datamunge_text** out, char** storage) {
  size_t i, width, used = 0;
  *out = NULL;
  *storage = NULL;
  if (nnames != 0 && nnames != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: wrong number of category names", who);
  *out = (datamunge_text*)cp_array(k, sizeof(datamunge_text));
  if (!*out) return cp_nomem();
  if (nnames != 0) {
    for (i = 0; i < k; ++i) (*out)[i] = names[i];
    return DATAMUNGE_OK;
  }
  width = strlen(prefix) + 24;
  *storage = (char*)cp_array(k, width);
  if (!*storage) {
    datamunge_free(*out);
    *out = NULL;
    return cp_nomem();
  }
  for (i = 0; i < k; ++i) {
    const int len = datamunge_text_snprintf(*storage + used, width, "%s%zu", prefix, i + 1);
    (*out)[i] = datamunge_text_n(*storage + used, (size_t)len);
    used += (size_t)len + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Residuals of a validated table. */
static void cp_residuals(const double* table, size_t nrows, size_t ncols, const cp_margins* m, double* out) {
  size_t i, j;
  for (i = 0; i < nrows * ncols; ++i) out[i] = 0.0;
  for (i = 0; i < nrows; ++i)
    for (j = 0; j < ncols; ++j) {
      const double e = m->row[i] * m->col[j] / m->n;
      if (e > 0) out[i * ncols + j] = (table[i * ncols + j] - e) / sqrt(e);
    }
}

datamunge_status datamunge_stats_pearson_residuals(const double* table, size_t n, size_t nrows, size_t ncols,
                                                   double* out) {
  cp_margins m;
  DATAMUNGE_TRY(cp_margins_of(table, n, nrows, ncols, "pearson_residuals", &m));
  cp_residuals(table, nrows, ncols, &m, out);
  cp_margins_free(&m);
  return DATAMUNGE_OK;
}

/** @brief The chi-squared subtitle. */
static datamunge_status cp_chi_text(datamunge_plot_PlotBuilder* p, const double* res, size_t r, size_t c) {
  datamunge_text_buffer b = {0};
  double x2 = 0, df, pv = 1.0;
  size_t i;
  for (i = 0; i < r * c; ++i) x2 += res[i] * res[i];
  df = (double)((r - 1) * (c - 1));
  if (df > 0) {
    double cdf = 0;
    DATAMUNGE_TRY(datamunge_random_chi_squared_cdf(x2, df, &cdf));
    pv = 1 - cdf;
  }
  datamunge_text_appendf(&b, "X² = %.1f on %g df, p ", x2, df);
  if (pv < 1e-4)
    datamunge_text_appendf(&b, "< 0.0001");
  else
    datamunge_text_appendf(&b, "= %.2g", pv);
  datamunge_text_appendf(&b, "; blue above, red below independence; |r| ≥ 2 pale, ≥ 4 strong");
  return cp_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b);
}

/** @brief Shared state of the mosaic and association plots. */
typedef struct cp_table {
  cp_margins m;
  datamunge_text* rn;
  char* rn_storage;
  datamunge_text* cn;
  char* cn_storage;
  double* res;
} cp_table;

static void cp_table_free(cp_table* t) {
  cp_margins_free(&t->m);
  datamunge_free(t->rn);
  datamunge_free(t->rn_storage);
  datamunge_free(t->cn);
  datamunge_free(t->cn_storage);
  datamunge_free(t->res);
}

static datamunge_status cp_table_init(const double* table, size_t n, size_t nrows, size_t ncols,
                                      const datamunge_text* row_names, size_t n_row_names,
                                      const datamunge_text* col_names, size_t n_col_names, const char* who,
                                      cp_table* t) {
  datamunge_status st;
  memset(t, 0, sizeof *t);
  st = cp_margins_of(table, n, nrows, ncols, who, &t->m);
  if (st == DATAMUNGE_OK) st = cp_names(row_names, n_row_names, nrows, "R", who, &t->rn, &t->rn_storage);
  if (st == DATAMUNGE_OK) st = cp_names(col_names, n_col_names, ncols, "C", who, &t->cn, &t->cn_storage);
  if (st == DATAMUNGE_OK) {
    t->res = (double*)cp_array(n, sizeof(double));
    if (!t->res) st = cp_nomem();
  }
  if (st == DATAMUNGE_OK) cp_residuals(table, nrows, ncols, &t->m, t->res);
  if (st != DATAMUNGE_OK) cp_table_free(t);
  return st;
}

static datamunge_status cp_mosaic(datamunge_plot_PlotBuilder* p, const double* table, size_t nrows, size_t ncols,
                                  const cp_table* t, datamunge_text row_label, datamunge_text col_label, double* xt,
                                  double* yt, datamunge_text* yl) {
  const double gx = 0.015, gy = 0.015;
  const double wtot = 1 - gx * (double)(nrows - 1);
  datamunge_plot_PlotSettings* s;
  double x = 0;
  size_t i, j, ny = 0;
  for (i = 0; i < nrows; ++i) {
    const double w = wtot * t->m.row[i] / t->m.n;
    double ncells = 0, htot, y = 1;
    for (j = 0; j < ncols; ++j) ncells += t->m.col[j] > 0;
    htot = 1 - gy * (ncells - 1);
    for (j = 0; j < ncols; ++j) {
      double h;
      if (t->m.col[j] == 0) continue;
      h = t->m.row[i] > 0 ? htot * table[i * ncols + j] / t->m.row[i] : 0;
      if (w > 0 && h > 0) DATAMUNGE_TRY(cp_rect(p, x, y - h, x + w, y, cp_shade(t->res[i * ncols + j])));
      if (i == 0) yt[ny] = y - h / 2, yl[ny] = t->cn[j], ++ny;
      y -= h + gy;
    }
    xt[i] = x + w / 2;
    x += w + gx;
  }
  for (i = 0; i < ny / 2; ++i) {
    const double ty = yt[i];
    const datamunge_text tl = yl[i];
    yt[i] = yt[ny - 1 - i], yt[ny - 1 - i] = ty;
    yl[i] = yl[ny - 1 - i], yl[ny - 1 - i] = tl;
  }
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, xt, nrows, t->rn, nrows));
  DATAMUNGE_TRY(datamunge_plot_y_ticks(p, yt, ny, yl, ny));
  datamunge_plot_settings(p)->show_grid = false;
  DATAMUNGE_TRY(cp_text(p, DATAMUNGE_PLOT_TITLE, "Mosaic plot"));
  DATAMUNGE_TRY(cp_chi_text(p, t->res, nrows, ncols));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, row_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, col_label));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -0.01, 1.01));
  return datamunge_plot_PlotSettings_set_y_limits(s, -0.01, 1.01);
}

datamunge_status datamunge_stats_plot_mosaic(datamunge_plot_PlotBuilder* p, const double* table, size_t n,
                                             size_t nrows, size_t ncols, const datamunge_text* row_names,
                                             size_t n_row_names, const datamunge_text* col_names, size_t n_col_names,
                                             datamunge_text row_label, datamunge_text col_label) {
  cp_table t;
  double *xt, *yt;
  datamunge_text* yl;
  datamunge_status st;
  DATAMUNGE_TRY(
      cp_table_init(table, n, nrows, ncols, row_names, n_row_names, col_names, n_col_names, "plot_mosaic", &t));
  xt = (double*)cp_array(nrows, sizeof(double));
  yt = (double*)cp_array(ncols, sizeof(double));
  yl = (datamunge_text*)cp_array(ncols, sizeof(datamunge_text));
  st = xt && yt && yl ? cp_mosaic(p, table, nrows, ncols, &t, row_label, col_label, xt, yt, yl) : cp_nomem();
  datamunge_free(xt);
  datamunge_free(yt);
  datamunge_free(yl);
  cp_table_free(&t);
  return st;
}

static datamunge_status cp_association(datamunge_plot_PlotBuilder* p, size_t nrows, size_t ncols, const cp_table* t,
                                       datamunge_text row_label, datamunge_text col_label, double* slot, double* cx,
                                       double* base, double* yt, datamunge_text* yl) {
  static const char sub[] = "bar height: Pearson residual; width ∝ √expected; area ∝ observed − expected";
  const cp_margins* m = &t->m;
  datamunge_plot_PlotSettings* s;
  double total = 0, gap, x = 0, xmax, rmax = 0, rgap, y = 0;
  size_t i, j;
  for (j = 0; j < ncols; ++j) {
    slot[j] = 0.0;
    for (i = 0; i < nrows; ++i) {
      const double e = sqrt(m->row[i] * m->col[j] / m->n);
      slot[j] = slot[j] < e ? e : slot[j];
    }
    total += slot[j];
  }
  gap = 0.15 * total / (double)ncols;
  for (j = 0; j < ncols; ++j) cx[j] = x + slot[j] / 2, x += slot[j] + gap;
  xmax = x - gap;
  for (i = 0; i < nrows * ncols; ++i) {
    const double a = fabs(t->res[i]);
    rmax = rmax < a ? a : rmax;
  }
  rgap = 0.15 * rmax;
  for (i = 0; i < nrows; ++i) {
    double up = 0, down = 0, x0, x1, y0, y1;
    for (j = 0; j < ncols; ++j) {
      const double r = t->res[i * ncols + j];
      up = up < r ? r : up;
      down = r < down ? r : down;
    }
    base[i] = y - up;
    for (j = 0; j < ncols; ++j) {
      const double r = t->res[i * ncols + j], w = sqrt(m->row[i] * m->col[j] / m->n);
      if (r != 0 && w > 0)
        DATAMUNGE_TRY(cp_rect(p, cx[j] - w / 2, base[i] + (r < 0.0 ? r : 0.0), cx[j] + w / 2,
                              base[i] + (0.0 < r ? r : 0.0), cp_shade(r)));
    }
    x0 = -0.02 * xmax, x1 = 1.02 * xmax, y0 = base[i], y1 = base[i];
    DATAMUNGE_TRY(datamunge_plot_segments(p, &x0, 1, &y0, 1, &x1, 1, &y1, 1, cp_ink, 1.0));
    y = base[i] + down - rgap;
  }
  for (i = 0; i < nrows; ++i) yt[i] = base[nrows - 1 - i], yl[i] = t->rn[nrows - 1 - i];
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, cx, ncols, t->cn, ncols));
  DATAMUNGE_TRY(datamunge_plot_y_ticks(p, yt, nrows, yl, nrows));
  datamunge_plot_settings(p)->show_grid = false;
  DATAMUNGE_TRY(cp_text(p, DATAMUNGE_PLOT_TITLE, "Association plot"));
  DATAMUNGE_TRY(cp_text(p, DATAMUNGE_PLOT_SUBTITLE, sub));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, col_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, row_label));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -0.04 * xmax, 1.04 * xmax));
  return datamunge_plot_PlotSettings_set_y_limits(s, y + 0.5 * rgap, 0.5 * rgap);
}

datamunge_status datamunge_stats_plot_association(datamunge_plot_PlotBuilder* p, const double* table, size_t n,
                                                  size_t nrows, size_t ncols, const datamunge_text* row_names,
                                                  size_t n_row_names, const datamunge_text* col_names,
                                                  size_t n_col_names, datamunge_text row_label,
                                                  datamunge_text col_label) {
  cp_table t;
  double *slot, *cx, *base, *yt;
  datamunge_text* yl;
  datamunge_status st;
  DATAMUNGE_TRY(cp_table_init(table, n, nrows, ncols, row_names, n_row_names, col_names, n_col_names,
                              "plot_association", &t));
  slot = (double*)cp_array(ncols, sizeof(double));
  cx = (double*)cp_array(ncols, sizeof(double));
  base = (double*)cp_array(nrows, sizeof(double));
  yt = (double*)cp_array(nrows, sizeof(double));
  yl = (datamunge_text*)cp_array(nrows, sizeof(datamunge_text));
  st = slot && cx && base && yt && yl
           ? cp_association(p, nrows, ncols, &t, row_label, col_label, slot, cx, base, yt, yl)
           : cp_nomem();
  datamunge_free(slot);
  datamunge_free(cx);
  datamunge_free(base);
  datamunge_free(yt);
  datamunge_free(yl);
  cp_table_free(&t);
  return st;
}

/* ------------------------------------------------------------------ fourfold */

/** @brief Standardized cells for odds ratio @p psi. */
static void cp_cells(double psi, double out[4]) {
  const double s = sqrt(psi);
  out[0] = s / (2 * (1 + s));
  out[1] = 1 / (2 * (1 + s));
  out[2] = 1 / (2 * (1 + s));
  out[3] = s / (2 * (1 + s));
}

/** @brief Appends the 41 points of quadrant @p q's arc of @p radius. */
static void cp_arc(int q, double radius, double* xs, double* ys) {
  const double a0[4] = {CP_PI / 2, 0, CP_PI, 1.5 * CP_PI};
  int s;
  for (s = 0; s <= 40; ++s) {
    const double a = a0[q] + CP_PI / 2 * s / 40.0;
    xs[s] = radius * cos(a), ys[s] = radius * sin(a);
  }
}

/** @brief Radius for a standardized cell proportion: 1 at 1/4 (independence). */
static double cp_radius(double prop) { return 2 * sqrt(prop); }

static datamunge_status cp_fourfold_panel(datamunge_plot_PlotBuilder* p, const double* n, datamunge_text stratum,
                                          const datamunge_text* row_names, const datamunge_text* col_names,
                                          double z) {
  static const double sx[4] = {-1, 1, -1, 1}, sy[4] = {1, 1, -1, -1};
  const datamunge_plot_RGB ring = cp_rgb(17, 24, 39, 0.75);
  double a[4], lor, se, lo, hi, c[4], xs[42], ys[42];
  datamunge_text_buffer b = {0};
  datamunge_plot_PlotSettings* s;
  bool sig, zero = false;
  int q, k;
  for (q = 0; q < 4; ++q)
    if (!(n[q] >= 0) || !isfinite(n[q]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: counts must be nonnegative");
  if (n[0] + n[1] == 0 || n[2] + n[3] == 0 || n[0] + n[2] == 0 || n[1] + n[3] == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: a row or column is empty");
  for (q = 0; q < 4; ++q) a[q] = n[q], zero = zero || n[q] == 0;
  if (zero)
    for (q = 0; q < 4; ++q) a[q] += 0.5;
  lor = log(a[0] * a[3] / (a[1] * a[2]));
  se = sqrt(1 / a[0] + 1 / a[1] + 1 / a[2] + 1 / a[3]);
  lo = exp(lor - z * se), hi = exp(lor + z * se);
  sig = lo > 1 || hi < 1;
  cp_cells(exp(lor), c);
  for (q = 0; q < 4; ++q) {
    const bool diag = q == 0 || q == 3;
    datamunge_plot_RGB fill = diag ? cp_blue : cp_red;
    const double psis[2] = {lo, hi};
    fill.alpha = sig ? 0.85 : 0.35;
    xs[0] = 0, ys[0] = 0;
    cp_arc(q, cp_radius(c[q]), xs + 1, ys + 1);
    DATAMUNGE_TRY(datamunge_plot_polygon(p, xs, 42, ys, 42, fill, true));
    for (k = 0; k < 2; ++k) {
      double cc[4];
      cp_cells(psis[k], cc);
      cp_arc(q, cp_radius(cc[q]), xs, ys);
      DATAMUNGE_TRY(datamunge_plot_line(p, xs, 41, ys, 41, datamunge_text_of(""), ring, 1.0));
    }
    datamunge_text_appendf(&b, "%g", n[q]);
    DATAMUNGE_TRY(cp_label_buffer(p, sx[q] * 1.25, sy[q] * 1.38, &b, cp_ink, 12));
  }
  {
    const double x0[2] = {-1.5, 0}, y0[2] = {0, -1.5}, x1[2] = {1.5, 0}, y1[2] = {0, 1.5};
    DATAMUNGE_TRY(datamunge_plot_segments(p, x0, 2, y0, 2, x1, 2, y1, 2, cp_grey, 0.8));
  }
  datamunge_text_append(&b, col_names[0]);
  datamunge_text_append(&b, datamunge_text_of("  |  "));
  datamunge_text_append(&b, col_names[1]);
  DATAMUNGE_TRY(cp_label_buffer(p, 0, 1.62, &b, cp_ink, 11));
  DATAMUNGE_TRY(datamunge_plot_text(p, -1.62, 0.55, row_names[0], cp_ink, 11, 0.5));
  DATAMUNGE_TRY(datamunge_plot_text(p, -1.62, -0.55, row_names[1], cp_ink, 11, 0.5));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, stratum));
  datamunge_text_appendf(&b, "odds ratio %.2f [%.2f, %.2f]", exp(lor), lo, hi);
  DATAMUNGE_TRY(cp_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &b));
  DATAMUNGE_TRY(cp_text(p, DATAMUNGE_PLOT_X_LABEL, ""));
  DATAMUNGE_TRY(cp_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -2.0, 2.0));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, -1.6, 1.8));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  s->hide_axes = true;
  s->show_grid = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_fourfold(datamunge_plot_PlotBuilder* const* panels, const double* tables,
                                               size_t k, const datamunge_text* strata, size_t n_strata,
                                               const datamunge_text* row_names, size_t n_row_names,
                                               const datamunge_text* col_names, size_t n_col_names,
                                               double confidence, size_t columns, size_t* rows_out,
                                               size_t* cols_out) {
  datamunge_text* sn = NULL;
  char* storage = NULL;
  double z = 0;
  size_t t, cols;
  datamunge_status st = DATAMUNGE_OK;
  if (k == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: no tables");
  if (n_row_names != 2 || n_col_names != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: need two row and two column names");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: confidence must lie in (0, 1)");
  if (columns == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fourfold: zero columns");
  DATAMUNGE_TRY(cp_names(strata, n_strata, k, "Stratum ", "plot_fourfold", &sn, &storage));
  st = datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z);
  cols = columns < k ? columns : k;
  if (rows_out) *rows_out = (k + cols - 1) / cols;
  if (cols_out) *cols_out = cols;
  for (t = 0; st == DATAMUNGE_OK && t < k; ++t)
    st = cp_fourfold_panel(panels[t], tables + 4 * t, sn[t], row_names, col_names, z);
  datamunge_free(sn);
  datamunge_free(storage);
  return st;
}
