/** @file did_plots.c
 *  @brief Event-study and group-trend figures.
 */
#include <datamunge/causal/did_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "../stats/detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status dp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status dp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = dp_text(p, which, s);
  datamunge_free(s);
  return st;
}

/** @brief Allocates @p n doubles (at least one), or fails with DATAMUNGE_NO_MEMORY. */
static datamunge_status dp_alloc(size_t n, size_t size, void** out) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "did_plots: out of memory");
  *out = datamunge_alloc(n * size);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "did_plots: out of memory");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_plot_event_study(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_causal_AggregatedEffect* es, size_t n,
                                                   const datamunge_causal_AggregatedEffect* d, const double* truth,
                                                   size_t ntruth) {
  static const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK, light = DATAMUNGE_STATS_PLOT_LIGHT,
                                  grey = DATAMUNGE_STATS_PLOT_GREY, blue = DATAMUNGE_STATS_PLOT_BLUE,
                                  red = DATAMUNGE_STATS_PLOT_RED;
  double *buf = NULL, *px, *py, *pl, *pu, *qx, *qy, *ql, *qu, *tx;
  size_t np = 0, nq = 0, pre = 0, excl = 0, i;
  double lo = 0, hi = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_event_study: empty event study");
  if (ntruth != 0 && ntruth != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_event_study: one true value per event time");
  if (n > SIZE_MAX / 9) return datamunge_error(DATAMUNGE_NO_MEMORY, "did_plots: out of memory");
  DATAMUNGE_TRY(dp_alloc(9 * n, sizeof(double), (void**)&buf));
  px = buf, py = px + n, pl = py + n, pu = pl + n, qx = pu + n, qy = qx + n, ql = qy + n, qu = ql + n, tx = qu + n;
  for (i = 0; i < n; ++i) {
    const datamunge_causal_AggregatedEffect* e = &es[i];
    const int post = e->key >= 0;
    const double l = isfinite(e->lower) ? e->lower : e->att, u = isfinite(e->upper) ? e->upper : e->att;
    if (post) {
      qx[nq] = e->key, qy[nq] = e->att, ql[nq] = l, qu[nq] = u, ++nq;
    } else {
      px[np] = e->key, py[np] = e->att, pl[np] = l, pu[np] = u, ++np;
      if (isfinite(e->standard_error)) {
        ++pre;
        excl += e->lower > 0 || e->upper < 0;
      }
    }
  }
  if ((st = datamunge_plot_abline(p, 0, 0.0, ink, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline_v(p, -0.5, light, 1.0)) != DATAMUNGE_OK) goto done;
  if (np) {
    if ((st = datamunge_plot_segments(p, px, np, pl, np, px, np, pu, np, grey, 2.0)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, px, np, py, np, datamunge_text_of("pre-adoption"), grey, 5)) != DATAMUNGE_OK)
      goto done;
  }
  if (nq) {
    if ((st = datamunge_plot_segments(p, qx, nq, ql, nq, qx, nq, qu, nq, blue, 2.0)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, qx, nq, qy, nq, datamunge_text_of("post-adoption"), blue, 5)) != DATAMUNGE_OK)
      goto done;
  }
  if (ntruth) {
    for (i = 0; i < n; ++i) tx[i] = es[i].key;
    if ((st = datamunge_plot_line(p, tx, n, truth, ntruth, datamunge_text_of("true effect"), red, 1.8)) !=
        DATAMUNGE_OK)
      goto done;
  }
  for (i = 0; i < np; ++i) lo = pl[i] < lo ? pl[i] : lo;
  for (i = 0; i < nq; ++i) lo = ql[i] < lo ? ql[i] : lo;
  for (i = 0; i < np; ++i) hi = hi < pu[i] ? pu[i] : hi;
  for (i = 0; i < nq; ++i) hi = hi < qu[i] ? qu[i] : hi;
  for (i = 0; i < ntruth; ++i) {
    lo = truth[i] < lo ? truth[i] : lo;
    hi = hi < truth[i] ? truth[i] : hi;
  }
  if ((st = dp_text(p, DATAMUNGE_PLOT_TITLE, "Event study")) != DATAMUNGE_OK) goto done;
  if ((st = dp_textf(p, DATAMUNGE_PLOT_SUBTITLE,
                     "pre-adoption: %zu of %zu intervals exclude 0; mean post effect %.3g [%.3g, %.3g]", excl, pre,
                     d->att, d->lower, d->upper)) != DATAMUNGE_OK)
    goto done;
  if ((st = dp_text(p, DATAMUNGE_PLOT_X_LABEL, "Periods since adoption")) != DATAMUNGE_OK) goto done;
  if ((st = dp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Effect")) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.08 * (hi - lo),
                                                hi + 0.25 * (hi - lo));
done:
  datamunge_free(buf);
  return st;
}

/** @brief Rows sorted by (cohort, period) under `<`, for the stable merge sort. */
typedef struct dp_rows {
  const double* cohort; /**< Cohort of each row. */
  const double* period; /**< Period of each row. */
} dp_rows;

/** @brief Whether row @p a orders before row @p b by (cohort, period). */
static int dp_less(const dp_rows* r, size_t a, size_t b) {
  if (r->cohort[a] < r->cohort[b]) return 1;
  if (r->cohort[b] < r->cohort[a]) return 0;
  return r->period[a] < r->period[b];
}

/** @brief Stable bottom-up merge sort of the row indices @p idx (scratch @p tmp of the same size). */
static void dp_sort(const dp_rows* r, size_t* idx, size_t* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = dp_less(r, idx[b], idx[a]) ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

/** @brief Whether two keys are equivalent under `<`. */
static int dp_same(double a, double b) { return !(a < b) && !(b < a); }

/** @brief Cohort/period cells: per cohort a contiguous run of cells in increasing period order. */
typedef struct dp_cells {
  double* t;      /**< Period key of each cell. */
  double* sum;    /**< Sum of the outcomes in the cell, in row order. */
  double* cnt;    /**< Number of rows in the cell. */
  double* g;      /**< Key of each cohort. */
  size_t* first;  /**< First cell of each cohort (ngroups + 1 entries). */
  size_t ngroups; /**< Number of cohorts. */
} dp_cells;

/** @brief Index of the cohort equivalent to @p g, or SIZE_MAX. */
static size_t dp_find_group(const dp_cells* c, double g) {
  size_t i;
  for (i = 0; i < c->ngroups; ++i)
    if (dp_same(c->g[i], g)) return i;
  return SIZE_MAX;
}

/** @brief Mean outcome of cohort @p gi at period @p t (NaN when there is no such cell). */
static double dp_mean_at(const dp_cells* c, size_t gi, double t) {
  size_t k;
  for (k = c->first[gi]; k < c->first[gi + 1]; ++k)
    if (dp_same(c->t[k], t)) return c->sum[k] / c->cnt[k];
  return NAN;
}

datamunge_status datamunge_causal_plot_did_trends(datamunge_plot_PlotBuilder* p, const double* unit, size_t nunit,
                                                  const double* period, size_t nperiod, const double* cohort,
                                                  size_t ncohort, const double* outcome, size_t noutcome) {
  static const datamunge_plot_RGB palette[6] = {{37, 99, 235, 1.0},  {220, 38, 38, 1.0}, {22, 163, 74, 1.0},
                                                {217, 119, 6, 1.0},  {124, 58, 237, 1.0}, {8, 145, 178, 1.0}};
  static const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  const size_t n = nunit;
  size_t *idx = NULL, *tmp = NULL, i, k = 0, gi, zero;
  double* work = NULL;
  dp_cells c;
  dp_rows rows;
  double lo = 1e300, hi = -1e300;
  datamunge_status st = DATAMUNGE_OK;
  (void)unit;
  if (nperiod != n || ncohort != n || noutcome != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_did_trends: all columns must have the same length");
  memset(&c, 0, sizeof c);
  rows.cohort = cohort, rows.period = period;
  /* work: t, sum, cnt, g (n each), then per cohort plotting arrays x, y (n), cx, cy (n + 1),
     dash ends x0, y0, x1, y1 (4 n each). */
  if (n > (SIZE_MAX / sizeof(double) - 2) / 24) return datamunge_error(DATAMUNGE_NO_MEMORY, "did_plots: out of memory");
  if ((st = dp_alloc(2 * n + 1, sizeof(size_t), (void**)&idx)) != DATAMUNGE_OK) return st;
  if ((st = dp_alloc(24 * n + 2, sizeof(double), (void**)&work)) != DATAMUNGE_OK) goto done;
  tmp = idx + n;
  c.first = idx + n; /* reused after sorting: cohort starts (at most n + 1) */
  c.t = work, c.sum = work + n, c.cnt = work + 2 * n, c.g = work + 3 * n;
  for (i = 0; i < n; ++i) idx[i] = i;
  dp_sort(&rows, idx, tmp, n);
  {
    size_t ncells = 0, r = 0;
    while (r < n) {
      /* One cohort: rows r .. e - 1 in the sorted order. */
      size_t e = r + 1, minrow = idx[r];
      while (e < n && dp_same(cohort[idx[e]], cohort[idx[r]])) ++e;
      for (i = r; i < e; ++i) minrow = idx[i] < minrow ? idx[i] : minrow;
      c.g[c.ngroups] = cohort[minrow];
      c.first[c.ngroups++] = ncells;
      for (i = r; i < e; ++i) {
        const size_t row = idx[i];
        if (i == r || !dp_same(period[row], c.t[ncells - 1])) {
          c.t[ncells] = period[row], c.sum[ncells] = 0.0, c.cnt[ncells] = 0.0;
          ++ncells;
        }
        c.sum[ncells - 1] += outcome[row], c.cnt[ncells - 1] += 1;
      }
      r = e;
    }
    c.first[c.ngroups] = ncells;
  }
  zero = dp_find_group(&c, 0.0);
  if (zero == SIZE_MAX) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_did_trends: need never-treated units (cohort 0)");
    goto done;
  }
  for (gi = 0; gi < c.ngroups; ++gi) {
    const double g = c.g[gi];
    const size_t c0 = c.first[gi], m = c.first[gi + 1] - c0;
    double *x = work + 4 * n, *y = x + n, *cx = y + n, *cy = cx + n + 1, *x0 = cy + n + 1, *y0 = x0 + 4 * n,
           *x1 = y0 + 4 * n, *y1 = x1 + 4 * n;
    datamunge_plot_RGB col;
    double base, cbase;
    size_t ncx = 0, j;
    for (j = 0; j < m; ++j) x[j] = c.t[c0 + j], y[j] = c.sum[c0 + j] / c.cnt[c0 + j];
    for (j = 0; j < m; ++j) {
      lo = y[j] < lo ? y[j] : lo;
      hi = hi < y[j] ? y[j] : hi;
    }
    col = g == 0 ? ink : palette[k++ % 6];
    if (g == 0) {
      st = datamunge_plot_line(p, x, m, y, m, datamunge_text_of("never treated"), col, 2.0);
    } else {
      datamunge_text_buffer label = {0};
      char* s = NULL;
      datamunge_text_appendf(&label, "adopt in %g", g);
      if ((st = datamunge_text_take(&label, &s)) != DATAMUNGE_OK) goto done;
      st = datamunge_plot_line(p, x, m, y, m, datamunge_text_of(s), col, 2.0);
      datamunge_free(s);
    }
    if (st != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, x, m, y, m, datamunge_text_of(""), col, 3.5)) != DATAMUNGE_OK) goto done;
    if (g == 0) continue;
    {
      datamunge_plot_RGB band = col;
      band.alpha = 0.35;
      if ((st = datamunge_plot_abline_v(p, g - 0.5, band, 1.0)) != DATAMUNGE_OK) goto done;
    }
    /* Counterfactual: mean at g - 1 plus the never-treated change since g - 1. */
    base = dp_mean_at(&c, gi, g - 1), cbase = dp_mean_at(&c, zero, g - 1);
    if (!isfinite(base) || !isfinite(cbase)) continue;
    cx[ncx] = g - 1, cy[ncx] = base, ++ncx;
    for (j = 0; j < m; ++j) {
      const double t = c.t[c0 + j];
      if (t >= g) {
        const double ct = dp_mean_at(&c, zero, t);
        if (isfinite(ct)) cx[ncx] = t, cy[ncx] = base + ct - cbase, ++ncx;
      }
    }
    for (j = 0; j < ncx; ++j) {
      lo = cy[j] < lo ? cy[j] : lo;
      hi = hi < cy[j] ? cy[j] : hi;
    }
    if (ncx >= 2) {
      /* Dashes drawn as short segments. */
      size_t nd = 0;
      int s;
      for (j = 0; j + 1 < ncx; ++j)
        for (s = 0; s < 4; ++s) {
          const double a = s / 4.0, b = a + 0.14;
          x0[nd] = cx[j] + a * (cx[j + 1] - cx[j]), y0[nd] = cy[j] + a * (cy[j + 1] - cy[j]);
          x1[nd] = cx[j] + b * (cx[j + 1] - cx[j]), y1[nd] = cy[j] + b * (cy[j + 1] - cy[j]);
          ++nd;
        }
      if ((st = datamunge_plot_segments(p, x0, nd, y0, nd, x1, nd, y1, nd, col, 2.0)) != DATAMUNGE_OK) goto done;
    }
  }
  if ((st = dp_text(p, DATAMUNGE_PLOT_TITLE, "Group means over time")) != DATAMUNGE_OK) goto done;
  if ((st = dp_text(p, DATAMUNGE_PLOT_SUBTITLE,
                    "dashed: counterfactual under parallel trends with never-treated units")) != DATAMUNGE_OK)
    goto done;
  if ((st = dp_text(p, DATAMUNGE_PLOT_X_LABEL, "Period")) != DATAMUNGE_OK) goto done;
  if ((st = dp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Mean outcome")) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo),
                                                hi + 0.5 * (hi - lo));
done:
  datamunge_free(work);
  datamunge_free(idx);
  return st;
}
