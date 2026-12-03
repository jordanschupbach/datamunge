/** @file rd_plots.c
 *  @brief Regression-discontinuity and running-variable density figures.
 */
#include <datamunge/causal/rd_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "../stats/detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status rp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status rp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = rp_text(p, which, s);
  datamunge_free(s);
  return st;
}

/** @brief Allocates @p n doubles (at least one), or fails with DATAMUNGE_NO_MEMORY. */
static datamunge_status rp_alloc(size_t n, double** out) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  *out = (double*)datamunge_alloc(n * sizeof(double));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Kernel weight at scaled distance u from the cutoff. */
static double rp_kernel(datamunge_causal_RdKernel k, double u) {
  const double a = fabs(u);
  if (a > 1) return 0.0;
  switch (k) {
    case DATAMUNGE_CAUSAL_RD_TRIANGULAR: return 1 - a;
    case DATAMUNGE_CAUSAL_RD_EPANECHNIKOV: return 0.75 * (1 - u * u);
    case DATAMUNGE_CAUSAL_RD_UNIFORM: return 0.5;
  }
  return 0.0;
}

/** @brief Kernel-weighted polynomial fit of order p in u = x - c by Gauss-Jordan elimination with
 *         partial pivoting; writes p + 1 coefficients (constant first) to @p beta. */
static datamunge_status rp_local_poly(const double* u, const double* y, size_t n, datamunge_causal_RdKernel k,
                                      double h, int p, double* beta) {
  const size_t m = (size_t)p + 1, w1 = m + 1;
  double *a, *pw;
  size_t i, r, c, j;
  if (m > SIZE_MAX / sizeof(double) / (w1 + 1)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  a = (double*)datamunge_alloc((m * w1 + m) * sizeof(double));
  if (!a) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  pw = a + m * w1;
  for (r = 0; r < m * w1; ++r) a[r] = 0.0;
  for (i = 0; i < n; ++i) {
    const double w = rp_kernel(k, u[i] / h);
    if (w <= 0) continue;
    for (r = 0; r < m; ++r) pw[r] = 1.0;
    for (r = 1; r < m; ++r) pw[r] = pw[r - 1] * u[i];
    for (r = 0; r < m; ++r) {
      for (c = 0; c < m; ++c) a[r * w1 + c] += w * pw[r] * pw[c];
      a[r * w1 + m] += w * pw[r] * y[i];
    }
  }
  for (c = 0; c < m; ++c) {
    size_t piv = c;
    for (r = c + 1; r < m; ++r)
      if (fabs(a[r * w1 + c]) > fabs(a[piv * w1 + c])) piv = r;
    if (piv != c)
      for (j = 0; j <= m; ++j) {
        const double t = a[c * w1 + j];
        a[c * w1 + j] = a[piv * w1 + j], a[piv * w1 + j] = t;
      }
    if (fabs(a[c * w1 + c]) < 1e-300) {
      datamunge_free(a);
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "plot_rd: singular local fit");
    }
    for (r = 0; r < m; ++r)
      if (r != c) {
        const double f = a[r * w1 + c] / a[c * w1 + c];
        for (j = c; j <= m; ++j) a[r * w1 + j] -= f * a[c * w1 + j];
      }
  }
  for (r = 0; r < m; ++r) beta[r] = a[r * w1 + m] / a[r * w1 + r];
  datamunge_free(a);
  return DATAMUNGE_OK;
}

/** @brief Evaluates the polynomial with coefficients b (constant first) at u. */
static double rp_eval_poly(const double* b, size_t m, double u) {
  double v = 0;
  size_t r;
  for (r = m; r-- > 0;) v = v * u + b[r];
  return v;
}

/** @brief Sharp-design estimate. */
static datamunge_status rp_fit(const double* outcome, size_t noutcome, const double* running, size_t n,
                               const datamunge_causal_RdOptions* o, datamunge_causal_RdResult* out) {
  return datamunge_causal_regression_discontinuity(outcome, noutcome, running, n, NULL, 0, o, out);
}

/** @brief The bandwidth-sensitivity panel. */
static datamunge_status rp_sensitivity(datamunge_plot_PlotBuilder* sens, const double* outcome, size_t noutcome,
                                       const double* running, size_t n, const datamunge_causal_RdOptions* options,
                                       const datamunge_causal_RdResult* fit, const double* scales, size_t nscales) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, blue = DATAMUNGE_STATS_PLOT_BLUE,
                                  ink = DATAMUNGE_STATS_PLOT_INK;
  double *buf = NULL, *sx, *est, *l, *u, ylo, yhi;
  size_t k;
  datamunge_status st;
  if (nscales > SIZE_MAX / 4) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  DATAMUNGE_TRY(rp_alloc(4 * nscales, &buf));
  sx = buf, est = sx + nscales, l = est + nscales, u = l + nscales;
  for (k = 0; k < nscales; ++k) {
    datamunge_causal_RdOptions o = *options;
    datamunge_causal_RdResult r;
    o.bandwidth = scales[k] * fit->h_left;
    o.bias_bandwidth = fit->b_left < o.bandwidth ? o.bandwidth : fit->b_left;
    if ((st = rp_fit(outcome, noutcome, running, n, &o, &r)) != DATAMUNGE_OK) goto done;
    sx[k] = o.bandwidth, est[k] = r.conventional.estimate;
    l[k] = r.robust.lower, u[k] = r.robust.upper;
  }
  if ((st = datamunge_plot_abline(sens, 0, 0.0, light, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline_v(sens, fit->h_left, light, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_segments(sens, sx, nscales, l, nscales, sx, nscales, u, nscales, blue, 2.0)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_points(sens, sx, nscales, est, nscales, datamunge_text_of(""), ink, 5)) != DATAMUNGE_OK)
    goto done;
  ylo = l[0], yhi = u[0];
  for (k = 1; k < nscales; ++k) {
    ylo = l[k] < ylo ? l[k] : ylo;
    yhi = yhi < u[k] ? u[k] : yhi;
  }
  ylo = ylo < 0.0 ? ylo : 0.0;
  yhi = 0.0 < yhi ? yhi : 0.0;
  if ((st = rp_text(sens, DATAMUNGE_PLOT_TITLE, "Estimate against bandwidth")) != DATAMUNGE_OK) goto done;
  if ((st = rp_text(sens, DATAMUNGE_PLOT_SUBTITLE, "conventional estimate, robust 95% CI; grey: selected h")) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = rp_text(sens, DATAMUNGE_PLOT_X_LABEL, "Bandwidth h")) != DATAMUNGE_OK) goto done;
  if ((st = rp_text(sens, DATAMUNGE_PLOT_Y_LABEL, "Jump at the cutoff")) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(sens), ylo - 0.08 * (yhi - ylo),
                                                yhi + 0.12 * (yhi - ylo));
done:
  datamunge_free(buf);
  return st;
}

/** @brief Points per side of the fitted curves of plot_rd() and plot_rd_density(). */
enum { RP_GRID = 60, RP_DENSITY_GRID = 40 };

datamunge_status datamunge_causal_plot_rd(datamunge_plot_PlotBuilder* main, datamunge_plot_PlotBuilder* sensitivity,
                                          const double* outcome, size_t noutcome, const double* running, size_t n,
                                          const datamunge_causal_RdOptions* options, size_t bins, const double* scales,
                                          size_t nscales) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, grey = DATAMUNGE_STATS_PLOT_GREY,
                                  blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  datamunge_causal_RdResult fit;
  double c, lo, hi, *buf = NULL, *bx, *by, *sum, *cnt, *u, *y;
  double *beta = NULL, grid[RP_GRID], gx[RP_GRID], gy[RP_GRID];
  size_t nb = 0, i, k;
  int side;
  datamunge_status st;
  if (bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rd: need at least one bin per side");
  for (k = 0; k < nscales; ++k)
    if (!(scales[k] > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rd: bandwidth scales must be positive");
  DATAMUNGE_TRY(rp_fit(outcome, noutcome, running, n, options, &fit));
  c = options->cutoff;
  lo = running[0], hi = running[0];
  for (i = 1; i < n; ++i) {
    if (running[i] < lo) lo = running[i];
    if (!(running[i] < hi)) hi = running[i];
  }
  if (bins > SIZE_MAX / 8 || n > SIZE_MAX / 8 - bins) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  DATAMUNGE_TRY(rp_alloc(4 * bins + 2 * n, &buf));
  /* buf: bx and by (2 bins each), then u and y (n each); bin sums and counts in their own block. */
  bx = buf, by = bx + 2 * bins;
  {
    double* scratch = NULL;
    if ((st = rp_alloc(2 * bins, &scratch)) != DATAMUNGE_OK) goto done;
    sum = scratch, cnt = scratch + bins;
    /* Binned means. */
    for (side = 0; side < 2; ++side) {
      const double a = side ? c : lo, b = side ? hi : c;
      const double width = (b - a) / (double)bins;
      for (k = 0; k < bins; ++k) sum[k] = 0.0, cnt[k] = 0.0;
      for (i = 0; i < n; ++i) {
        const int right = running[i] >= c;
        double v;
        size_t kk;
        if (right != (side == 1)) continue;
        v = (running[i] - a) / width;
        kk = (size_t)(0.0 < v ? v : 0.0);
        kk = kk < bins - 1 ? kk : bins - 1;
        sum[kk] += outcome[i], cnt[kk] += 1;
      }
      for (k = 0; k < bins; ++k)
        if (cnt[k] > 0) bx[nb] = a + ((double)k + 0.5) * width, by[nb] = sum[k] / cnt[k], ++nb;
    }
    datamunge_free(scratch);
  }
  u = by + 2 * bins, y = u + n;
  if ((st = rp_alloc((size_t)options->order + 1, &beta)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline_v(main, c, light, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(main, bx, nb, by, nb, datamunge_text_of("binned means"), grey, 4.5)) != DATAMUNGE_OK)
    goto done;
  for (side = 0; side < 2; ++side) {
    const double h = side ? fit.h_right : fit.h_left;
    size_t m = 0, j;
    double from, to;
    for (i = 0; i < n; ++i)
      if ((running[i] >= c) == (side == 1)) u[m] = running[i] - c, y[m] = outcome[i], ++m;
    if ((st = rp_local_poly(u, y, m, options->kernel, h, options->order, beta)) != DATAMUNGE_OK) goto done;
    from = side ? 0.0 : -(c - lo < h ? c - lo : h);
    to = side ? (hi - c < h ? hi - c : h) : 0.0;
    datamunge_stats_detail_linspace(from, to, RP_GRID, grid);
    for (j = 0; j < RP_GRID; ++j) gx[j] = c + grid[j], gy[j] = rp_eval_poly(beta, (size_t)(options->order + 1), grid[j]);
    if ((st = datamunge_plot_line(main, gx, RP_GRID, gy, RP_GRID, datamunge_text_of(side ? "" : "local polynomial fit"),
                                  blue, 2.2)) != DATAMUNGE_OK)
      goto done;
  }
  if ((st = datamunge_plot_segments(main, &c, 1, &fit.left_limit, 1, &c, 1, &fit.right_limit, 1, red, 3.0)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = rp_text(main, DATAMUNGE_PLOT_TITLE, "Regression discontinuity")) != DATAMUNGE_OK) goto done;
  if ((st = rp_textf(main, DATAMUNGE_PLOT_SUBTITLE, "jump %.3g; robust 95%% CI [%.3g, %.3g]; h = %.3g",
                     fit.conventional.estimate, fit.robust.lower, fit.robust.upper, fit.h_left)) != DATAMUNGE_OK)
    goto done;
  if ((st = rp_text(main, DATAMUNGE_PLOT_X_LABEL, "Running variable")) != DATAMUNGE_OK) goto done;
  if ((st = rp_text(main, DATAMUNGE_PLOT_Y_LABEL, "Outcome")) != DATAMUNGE_OK) goto done;
  {
    double ylo = by[0], yhi = by[0];
    for (k = 1; k < nb; ++k) {
      if (by[k] < ylo) ylo = by[k];
      if (yhi < by[k]) yhi = by[k];
    }
    if (fit.left_limit < ylo) ylo = fit.left_limit;
    if (fit.right_limit < ylo) ylo = fit.right_limit;
    if (yhi < fit.left_limit) yhi = fit.left_limit;
    if (yhi < fit.right_limit) yhi = fit.right_limit;
    if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(main), ylo - 0.05 * (yhi - ylo),
                                                       yhi + 0.25 * (yhi - ylo))) != DATAMUNGE_OK)
      goto done;
  }
  if (nscales) st = rp_sensitivity(sensitivity, outcome, noutcome, running, n, options, &fit, scales, nscales);
done:
  datamunge_free(beta);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_causal_plot_rd_density(datamunge_plot_PlotBuilder* p,
                                                  const datamunge_causal_RdDensityTest* test, size_t nheights,
                                                  double cutoff) {
  static const datamunge_plot_RGB fill = {191, 219, 254, 1.0}, blue = DATAMUNGE_STATS_PLOT_BLUE,
                                  light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED;
  const size_t nb = test->bin_count;
  const double b = test->bin_width, h = test->bandwidth;
  double top = 0, *buf = NULL, *u, *y, beta[2] = {0}, grid[RP_DENSITY_GRID], gx[RP_DENSITY_GRID], gy[RP_DENSITY_GRID];
  size_t k;
  int side;
  datamunge_status st = DATAMUNGE_OK;
  if (nb == 0 || nheights != nb) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rd_density: the test has no bins");
  for (k = 0; k < nb; ++k) {
    const double a = test->bin_centers[k] - b / 2, e = test->bin_centers[k] + b / 2, v = test->bin_heights[k];
    if (v > 0) {
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, v, v};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, fill, true));
    }
    top = top < v ? v : top;
  }
  if (nb > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rd: out of memory");
  DATAMUNGE_TRY(rp_alloc(2 * nb, &buf));
  u = buf, y = buf + nb;
  for (side = 0; side < 2; ++side) {
    size_t m = 0, j;
    for (k = 0; k < nb; ++k)
      if ((test->bin_centers[k] >= cutoff) == (side == 1))
        u[m] = test->bin_centers[k] - cutoff, y[m] = test->bin_heights[k], ++m;
    if (m < 2) continue;
    if ((st = rp_local_poly(u, y, m, DATAMUNGE_CAUSAL_RD_TRIANGULAR, h, 1, beta)) != DATAMUNGE_OK) goto done;
    datamunge_stats_detail_linspace(side ? 0.0 : -h, side ? h : 0.0, RP_DENSITY_GRID, grid);
    for (j = 0; j < RP_DENSITY_GRID; ++j) gx[j] = cutoff + grid[j], gy[j] = rp_eval_poly(beta, 2, grid[j]);
    if ((st = datamunge_plot_line(p, gx, RP_DENSITY_GRID, gy, RP_DENSITY_GRID, datamunge_text_of(""), blue, 2.2)) !=
        DATAMUNGE_OK)
      goto done;
  }
  if ((st = datamunge_plot_abline_v(p, cutoff, light, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_segments(p, &cutoff, 1, &test->density_left, 1, &cutoff, 1, &test->density_right, 1, red,
                                    3.0)) != DATAMUNGE_OK)
    goto done;
  if ((st = rp_text(p, DATAMUNGE_PLOT_TITLE, "Running-variable density")) != DATAMUNGE_OK) goto done;
  if ((st = rp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "log jump %.3f (SE %.3f), z = %.2f, p = %.3f; h = %.3g",
                     test->log_difference, test->standard_error, test->z, test->p_value, h)) != DATAMUNGE_OK)
    goto done;
  if ((st = rp_text(p, DATAMUNGE_PLOT_X_LABEL, "Running variable")) != DATAMUNGE_OK) goto done;
  if ((st = rp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Density")) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, top * 1.2);
done:
  datamunge_free(buf);
  return st;
}
