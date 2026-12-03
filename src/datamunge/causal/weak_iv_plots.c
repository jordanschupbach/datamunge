/** @file weak_iv_plots.c
 *  @brief First stage and Anderson–Rubin p-value function.
 */
#include <datamunge/causal/weak_iv_plots.h>

#include <datamunge/base/alloc.h>

#include "../stats/detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status wp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status wp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = wp_text(p, which, s);
  datamunge_free(s);
  return st;
}

/** @brief Allocates @p count doubles (at least one), or fails with DATAMUNGE_NO_MEMORY. */
static datamunge_status wp_alloc(size_t count, double** out) {
  if (count == 0) count = 1;
  if (count > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_weak_iv: out of memory");
  *out = (double*)datamunge_alloc(count * sizeof(double));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_weak_iv: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Residuals of each of the @p ny columns of @p ys (length @p len each, contiguous) after
 *         least-squares projection on the @p k columns of @p x (length @p len each); writes ny
 *         columns to @p out. */
static datamunge_status wp_residualize(const double* ys, size_t ny, const double* x, size_t k, size_t len,
                                       double* out) {
  double *a = NULL, *m;
  size_t r, c, i, j, q;
  if (k == 0) {
    if (ny && len) memcpy(out, ys, ny * len * sizeof(double));
    return DATAMUNGE_OK;
  }
  if (k > SIZE_MAX / sizeof(double) / (2 * k + 2)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_weak_iv: out of memory");
  DATAMUNGE_TRY(wp_alloc(k * k + k * (k + 1), &a));
  m = a + k * k;
  for (r = 0; r < k; ++r)
    for (c = 0; c < k; ++c) {
      double s = 0.0;
      for (i = 0; i < len; ++i) s += x[r * len + i] * x[c * len + i];
      a[r * k + c] = s;
    }
  for (q = 0; q < ny; ++q) {
    const double* y = ys + q * len;
    double* res = out + q * len;
    for (r = 0; r < k; ++r) {
      double s = 0;
      for (c = 0; c < k; ++c) m[r * (k + 1) + c] = a[r * k + c];
      for (i = 0; i < len; ++i) s += x[r * len + i] * y[i];
      m[r * (k + 1) + k] = s;
    }
    for (c = 0; c < k; ++c) {
      size_t piv = c;
      for (r = c + 1; r < k; ++r)
        if (fabs(m[r * (k + 1) + c]) > fabs(m[piv * (k + 1) + c])) piv = r;
      if (piv != c)
        for (j = 0; j <= k; ++j) {
          const double t = m[c * (k + 1) + j];
          m[c * (k + 1) + j] = m[piv * (k + 1) + j], m[piv * (k + 1) + j] = t;
        }
      if (fabs(m[c * (k + 1) + c]) < 1e-12) {
        datamunge_free(a);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weak_iv: collinear regressors");
      }
      for (r = 0; r < k; ++r)
        if (r != c) {
          const double f = m[r * (k + 1) + c] / m[c * (k + 1) + c];
          for (j = c; j <= k; ++j) m[r * (k + 1) + j] -= f * m[c * (k + 1) + j];
        }
    }
    if (res != y) memcpy(res, y, len * sizeof(double));
    for (r = 0; r < k; ++r) {
      const double b = m[r * (k + 1) + k] / m[r * (k + 1) + r];
      for (i = 0; i < len; ++i) res[i] -= b * x[r * len + i];
    }
  }
  datamunge_free(a);
  return DATAMUNGE_OK;
}

/** @brief Sorts @p v ascending with a stable merge sort (scratch @p tmp of the same size). */
static void wp_sort(double* v, double* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

/** @brief The first-stage panel. */
static datamunge_status wp_first(datamunge_plot_PlotBuilder* first, const double* endogenous, size_t n,
                                 const double* instruments, size_t icols, const double* controls, size_t ccols,
                                 bool intercept, const datamunge_causal_WeakIvInference* fit) {
  static const datamunge_plot_RGB slate = {100, 116, 139, 0.55}, blue = DATAMUNGE_STATS_PLOT_BLUE;
  const size_t kx = ccols + (intercept ? 1 : 0);
  double *buf = NULL, *x, *zcols, *zc, *dres, *resid, *fitted, lo, hi;
  size_t r, i;
  datamunge_status st;
  if (n && (kx + 2 * icols + 4) > SIZE_MAX / sizeof(double) / n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_weak_iv: out of memory");
  DATAMUNGE_TRY(wp_alloc((kx + 2 * icols + 4) * n, &buf));
  x = buf, zcols = x + kx * n, zc = zcols + icols * n, dres = zc + icols * n, resid = dres + n, fitted = resid + n;
  /* First stage after partialling out the controls (and intercept). */
  for (r = 0; r < ccols; ++r)
    for (i = 0; i < n; ++i) x[r * n + i] = controls[i * ccols + r];
  if (intercept)
    for (i = 0; i < n; ++i) x[ccols * n + i] = 1.0;
  for (r = 0; r < icols; ++r)
    for (i = 0; i < n; ++i) zcols[r * n + i] = instruments[i * icols + r];
  if ((st = wp_residualize(zcols, icols, x, kx, n, zc)) != DATAMUNGE_OK) goto done;
  if ((st = wp_residualize(endogenous, 1, x, kx, n, dres)) != DATAMUNGE_OK) goto done;
  /* Fitted values of d on the partialled instruments. */
  if ((st = wp_residualize(dres, 1, zc, icols, n, resid)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) fitted[i] = dres[i] - resid[i];
  if ((st = datamunge_plot_points(first, fitted, n, dres, n, datamunge_text_of(""), slate, 3.5)) != DATAMUNGE_OK)
    goto done;
  lo = dres[0], hi = dres[0];
  for (i = 1; i < n; ++i) {
    if (dres[i] < lo) lo = dres[i];
    if (!(dres[i] < hi)) hi = dres[i];
  }
  {
    const double ends[2] = {lo, hi};
    if ((st = datamunge_plot_line(first, ends, 2, ends, 2, datamunge_text_of(""), blue, 1.8)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(first), lo, hi)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(first), lo, hi)) != DATAMUNGE_OK) goto done;
  if ((st = wp_text(first, DATAMUNGE_PLOT_TITLE, "First stage")) != DATAMUNGE_OK) goto done;
  if ((st = wp_textf(first, DATAMUNGE_PLOT_SUBTITLE, "F = %.3g on %zu and %zu df", fit->first_stage_f, fit->df1,
                     fit->df2)) != DATAMUNGE_OK)
    goto done;
  if ((st = wp_text(first, DATAMUNGE_PLOT_X_LABEL, "Fit from the instruments")) != DATAMUNGE_OK) goto done;
  st = wp_text(first, DATAMUNGE_PLOT_Y_LABEL, "Endogenous regressor (controls partialled out)");
done:
  datamunge_free(buf);
  return st;
}

/** @brief Number of grid points when none are given. */
enum { WP_GRID = 201 };

datamunge_status datamunge_causal_plot_weak_iv(datamunge_plot_PlotBuilder* first, datamunge_plot_PlotBuilder* ar,
                                               const double* outcome, size_t noutcome, const double* endogenous,
                                               size_t n, const double* instruments, size_t irows, size_t icols,
                                               const double* controls, size_t crows, size_t ccols,
                                               const datamunge_causal_WeakIvOptions* options, const double* beta_grid,
                                               size_t ngrid) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, grey = DATAMUNGE_STATS_PLOT_GREY,
                                  red = DATAMUNGE_STATS_PLOT_RED, ink = DATAMUNGE_STATS_PLOT_INK;
  datamunge_causal_WeakIvInference fit;
  double *buf = NULL, *grid, *tmp, *pv, g0, g1;
  size_t m, i;
  const char* shape = "";
  datamunge_status st;
  const datamunge_causal_WeakIvOptions defaults = datamunge_causal_WeakIvOptions_default();
  if (!options) options = &defaults;
  DATAMUNGE_TRY(datamunge_causal_weak_iv_inference(outcome, noutcome, endogenous, n, instruments, irows, icols,
                                                   controls, crows, ccols, options, &fit));
  DATAMUNGE_TRY(wp_first(first, endogenous, n, instruments, icols, controls, ccols, options->intercept, &fit));
  m = ngrid ? ngrid : WP_GRID;
  if (m > SIZE_MAX / sizeof(double) / 3) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_weak_iv: out of memory");
  DATAMUNGE_TRY(wp_alloc(3 * m, &buf));
  grid = buf, tmp = grid + m, pv = tmp + m;
  if (ngrid) {
    memcpy(grid, beta_grid, ngrid * sizeof(double));
  } else {
    const double se8 = 8 * fit.tsls.standard_error, half = se8 < 1.0 ? 1.0 : se8;
    datamunge_stats_detail_linspace(fit.tsls.estimate - half, fit.tsls.estimate + half, WP_GRID, grid);
  }
  if (m < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weak_iv: need at least two grid points");
    goto done;
  }
  wp_sort(grid, tmp, m);
  for (i = 0; i < m; ++i) {
    datamunge_causal_WeakIvOptions o = *options;
    datamunge_causal_WeakIvInference r;
    o.null_value = grid[i];
    if ((st = datamunge_causal_weak_iv_inference(outcome, noutcome, endogenous, n, instruments, irows, icols, controls,
                                                 crows, ccols, &o, &r)) != DATAMUNGE_OK)
      goto done;
    pv[i] = r.ar_p_value;
  }
  g0 = grid[0], g1 = grid[m - 1];
  if ((st = datamunge_plot_line(ar, grid, m, pv, m, datamunge_text_of("Anderson–Rubin p-value"), blue, 2.2)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_abline(ar, options->alpha, 0.0, grey, 1.0)) != DATAMUNGE_OK) goto done;
  {
    /* AR set pieces clipped to the grid, at y = 1.1; 2SLS interval at y = 1.2. */
    double sx0[2], sx1[2], sy[2];
    size_t ns = 0, k;
    for (k = 0; k < fit.ar_set.piece_count && k < 2; ++k) {
      const double lo = fit.ar_set.pieces[k][0], hi = fit.ar_set.pieces[k][1];
      const double a = lo < g0 ? g0 : lo, b = g1 < hi ? g1 : hi;
      if (a <= b) sx0[ns] = a, sx1[ns] = b, sy[ns] = 1.1, ++ns;
    }
    if (ns && (st = datamunge_plot_segments(ar, sx0, ns, sy, ns, sx1, ns, sy, ns, blue, 4.0)) != DATAMUNGE_OK) goto done;
  }
  {
    const double a = fit.tsls.lower < g0 ? g0 : fit.tsls.lower, b = g1 < fit.tsls.upper ? g1 : fit.tsls.upper,
                 y = 1.2;
    if ((st = datamunge_plot_segments(ar, &a, 1, &y, 1, &b, 1, &y, 1, red, 4.0)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(ar, &fit.tsls.estimate, 1, &y, 1, datamunge_text_of(""), ink, 5)) != DATAMUNGE_OK)
      goto done;
  }
  if ((st = datamunge_plot_text(ar, 0.5 * (g0 + g1), 1.36,
                                datamunge_text_of("bars: AR set (blue), 2SLS Wald interval and estimate (red)"), ink, 12,
                                0.5)) != DATAMUNGE_OK)
    goto done;
  switch (fit.ar_set.shape) {
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL: shape = "bounded"; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS: shape = "two unbounded rays"; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_WHOLE_LINE: shape = "the whole line"; break;
    case DATAMUNGE_CAUSAL_CONFIDENCE_SET_EMPTY: shape = "empty"; break;
  }
  if ((st = wp_text(ar, DATAMUNGE_PLOT_TITLE, "Anderson–Rubin confidence set")) != DATAMUNGE_OK) goto done;
  if ((st = wp_textf(ar, DATAMUNGE_PLOT_SUBTITLE, "%g%% AR set is %s; 2SLS %.3g [%.3g, %.3g]",
                     100 * (1 - options->alpha), shape, fit.tsls.estimate, fit.tsls.lower, fit.tsls.upper)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = wp_text(ar, DATAMUNGE_PLOT_X_LABEL, "Hypothesised coefficient β₀")) != DATAMUNGE_OK) goto done;
  if ((st = wp_text(ar, DATAMUNGE_PLOT_Y_LABEL, "AR p-value")) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(ar), g0, g1)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(ar), 0, 1.44);
done:
  datamunge_free(buf);
  return st;
}
