/** @file functional_pca_plots.c
 *  @brief Functional PCA modes, scores and reconstructions.
 */
#include <datamunge/fda/functional_pca_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

#define FV DATAMUNGE_PLOT_FORMAT_VALUE_SIZE

static double fpp_at(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

/** @brief Formats into a fresh string (numbers as in the C locale); NULL when out of memory. */
static char* fpp_format(const char* format, ...) {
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
static datamunge_status fpp_set(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, char* s) {
  datamunge_status st;
  if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "functional PCA plots: out of memory");
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

/** @brief Line layer with a fresh label string (freed). */
static datamunge_status fpp_line(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n, char* label,
                                 datamunge_plot_RGB color, double width) {
  datamunge_status st;
  if (!label) return datamunge_error(DATAMUNGE_NO_MEMORY, "functional PCA plots: out of memory");
  st = datamunge_plot_line(p, x, n, y, n, datamunge_text_of(label), color, width);
  datamunge_free(label);
  return st;
}

static datamunge_status fpp_mode(datamunge_plot_PlotBuilder* p, const double* grid, size_t m, const double* mean,
                                 datamunge_cmat_f64 phi, size_t k, double ev, const double* explained, double mult,
                                 double* up, double* down) {
  static const datamunge_plot_RGB ink = {17, 24, 39, 1.0}, red = {220, 38, 38, 1.0}, blue = {37, 99, 235, 1.0};
  const double sd = sqrt(ev);
  double big = 0, at = m ? grid[0] : 0, lo = 1e300, hi = -1e300;
  char a[FV], b[FV], c[FV];
  size_t j;
  for (j = 0; j < m; ++j) {
    up[j] = mean[j] + mult * sd * fpp_at(phi, j, k), down[j] = mean[j] - mult * sd * fpp_at(phi, j, k);
    if (fabs(up[j] - mean[j]) > big) big = fabs(up[j] - mean[j]), at = grid[j];
  }
  datamunge_plot_format_value(mult, 3, a, sizeof a);
  DATAMUNGE_TRY(datamunge_plot_line(p, grid, m, mean, m, datamunge_text_of("mean"), ink, 2.4));
  DATAMUNGE_TRY(fpp_line(p, grid, up, m, fpp_format("mean + %s\xC2\xB7sd\xC2\xB7\xCF\x86", a), red, 1.8));
  DATAMUNGE_TRY(datamunge_plot_points(p, grid, m, up, m, datamunge_text_of(""), red, 3.0));
  DATAMUNGE_TRY(fpp_line(p, grid, down, m, fpp_format("mean \xE2\x88\x92 %s\xC2\xB7sd\xC2\xB7\xCF\x86", a), blue, 1.8));
  DATAMUNGE_TRY(datamunge_plot_points(p, grid, m, down, m, datamunge_text_of(""), blue, 3.0));
  for (j = 0; j < m; ++j) {
    double v = lo;
    v = up[j] < v ? up[j] : v;
    v = down[j] < v ? down[j] : v;
    v = mean[j] < v ? mean[j] : v;
    lo = v;
    v = hi;
    v = v < up[j] ? up[j] : v;
    v = v < down[j] ? down[j] : v;
    v = v < mean[j] ? mean[j] : v;
    hi = v;
  }
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo + 1e-12),
                                                         hi + 0.45 * (hi - lo + 1e-12)));
  if (explained) {
    datamunge_plot_format_value(100 * explained[k], 3, b, sizeof b);
    DATAMUNGE_TRY(fpp_set(p, DATAMUNGE_PLOT_TITLE, fpp_format("component %zu (%s%% of variance)", k + 1, b)));
  } else {
    DATAMUNGE_TRY(fpp_set(p, DATAMUNGE_PLOT_TITLE, fpp_format("component %zu", k + 1)));
  }
  datamunge_plot_format_value(big, 3, b, sizeof b);
  datamunge_plot_format_value(at, 4, c, sizeof c);
  DATAMUNGE_TRY(fpp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                        fpp_format("mean \xC2\xB1 %s\xC2\xB7sd: largest change %s at t = %s", a, b, c)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("t")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("curve value"));
}

datamunge_status datamunge_fda_plot_fpca_modes(datamunge_plot_PlotBuilder* panels, size_t n_panels, const double* grid,
                                              size_t m, const double* mean, size_t n_mean, datamunge_cmat_f64 phi,
                                              const double* ev, size_t n_ev, const double* explained,
                                              size_t n_explained, double mult) {
  const size_t K = phi.cols;
  double* work;
  size_t k;
  datamunge_status st = DATAMUNGE_OK;
  if (n_mean != m || phi.rows != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_modes: grid, mean and eigenfunctions disagree");
  if (K == 0 || n_ev < K)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_modes: need one eigenvalue per component");
  if (n_explained != 0 && n_explained < K)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_modes: one explained fraction per component");
  if (n_panels != K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_modes: one builder per component");
  if (m > SIZE_MAX / 2 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_modes: out of memory");
  work = (double*)datamunge_alloc((2 * m + 1) * sizeof *work);
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_modes: out of memory");
  for (k = 0; k < K && st == DATAMUNGE_OK; ++k) {
    if (ev[k] < 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_modes: eigenvalues must be nonnegative");
      break;
    }
    st = fpp_mode(&panels[k], grid, m, mean, phi, k, ev[k], n_explained ? explained : NULL, mult, work, work + m);
  }
  datamunge_free(work);
  return st;
}

datamunge_status datamunge_fda_plot_fpca_scores(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 S,
                                               const datamunge_text* labels, size_t n_labels, size_t cx, size_t cy) {
  static const datamunge_plot_RGB axis = {203, 213, 225, 1.0}, blue = {37, 99, 235, 1.0}, ink = {17, 24, 39, 1.0};
  const size_t n = S.rows;
  double *x, *y;
  double xmin, xmax, ymin, ymax, x0, x1, nudge, sdx, sdy;
  char a[FV], b[FV];
  size_t i;
  datamunge_status st = DATAMUNGE_OK;
  if (cx >= S.cols || cy >= S.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_scores: component out of range");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_scores: need at least two subjects");
  if (n_labels != 0 && n_labels != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_scores: one label per subject");
  if (n > SIZE_MAX / 2 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_scores: out of memory");
  x = (double*)datamunge_alloc(2 * n * sizeof *x);
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_scores: out of memory");
  y = x + n;
  for (i = 0; i < n; ++i) x[i] = fpp_at(S, i, cx), y[i] = fpp_at(S, i, cy);
  xmin = xmax = x[0], ymin = ymax = y[0];
  x0 = x1 = x[0];
  for (i = 1; i < n; ++i) {
    if (x[i] < xmin) xmin = x[i];
    if (xmax < x[i]) xmax = x[i];
    if (y[i] < ymin) ymin = y[i];
    if (ymax < y[i]) ymax = y[i];
    if (x[i] < x0) x0 = x[i];
    if (!(x[i] < x1)) x1 = x[i];
  }
  {
    double mx = 0, sx = 0, my = 0, sy = 0;
    for (i = 0; i < n; ++i) mx += x[i];
    mx /= (double)n;
    for (i = 0; i < n; ++i) sx += (x[i] - mx) * (x[i] - mx);
    sdx = sqrt(sx / (double)(n - 1));
    for (i = 0; i < n; ++i) my += y[i];
    my /= (double)n;
    for (i = 0; i < n; ++i) sy += (y[i] - my) * (y[i] - my);
    sdy = sqrt(sy / (double)(n - 1));
  }
  {
    const double vx[2] = {0.0, 0.0}, vy[2] = {ymin, ymax}, hx[2] = {xmin, xmax};
    if ((st = datamunge_plot_line(p, vx, 2, vy, 2, datamunge_text_of(""), axis, 1.0)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_line(p, hx, 2, vx, 2, datamunge_text_of(""), axis, 1.0)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_points(p, x, n, y, n, datamunge_text_of(""), blue, 5.0)) != DATAMUNGE_OK) goto done;
  nudge = 0.02 * (x1 - x0 > 0 ? x1 - x0 : 1.0);
  for (i = 0; i < n; ++i) {
    if (n_labels) {
      st = datamunge_plot_text(p, x[i] + nudge, y[i], labels[i], ink, 12.0, 0.0);
    } else {
      char num[32];
      datamunge_text_snprintf(num, sizeof num, "%zu", i + 1);
      st = datamunge_plot_text(p, x[i] + nudge, y[i], datamunge_text_of(num), ink, 12.0, 0.0);
    }
    if (st != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Functional PCA scores"))) != DATAMUNGE_OK)
    goto done;
  datamunge_plot_format_value(sdx, 3, a, sizeof a);
  datamunge_plot_format_value(sdy, 3, b, sizeof b);
  if ((st = fpp_set(p, DATAMUNGE_PLOT_SUBTITLE, fpp_format("%zu subjects; score SD %s and %s", n, a, b))) != DATAMUNGE_OK)
    goto done;
  if ((st = fpp_set(p, DATAMUNGE_PLOT_X_LABEL, fpp_format("score on component %zu", cx + 1))) != DATAMUNGE_OK) goto done;
  st = fpp_set(p, DATAMUNGE_PLOT_Y_LABEL, fpp_format("score on component %zu", cy + 1));
done:
  datamunge_free(x);
  return st;
}

static datamunge_status fpp_subject(datamunge_plot_PlotBuilder* p, const double* grid, size_t m,
                                    datamunge_cmat_f64 curves, const double* mean, datamunge_cmat_f64 phi,
                                    datamunge_cmat_f64 S, size_t i, const size_t* levels, size_t n_levels, double* obs,
                                    double* r) {
  static const datamunge_plot_RGB ink = {17, 24, 39, 1.0};
  const size_t K = phi.cols;
  const datamunge_plot_RGB* pal = NULL;
  const size_t npal = datamunge_plot_class_palette(&pal);
  datamunge_text_buffer sub = {0};
  char* s = NULL;
  char a[FV];
  size_t j, q, c;
  datamunge_status st = DATAMUNGE_OK;
  for (j = 0; j < m; ++j) obs[j] = fpp_at(curves, i, j);
  datamunge_text_appendf(&sub, "RMSE");
  for (q = 0; q < n_levels; ++q) {
    const size_t k = levels[q];
    double sse = 0;
    if (k > K) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_reconstruction: level exceeds the components");
      goto done;
    }
    for (j = 0; j < m; ++j) {
      r[j] = mean[j];
      for (c = 0; c < k; ++c) r[j] += fpp_at(S, i, c) * fpp_at(phi, j, c);
      sse += (r[j] - obs[j]) * (r[j] - obs[j]);
    }
    if ((st = fpp_line(p, grid, r, m, fpp_format("k = %zu", k), pal[q % npal], 2.0)) != DATAMUNGE_OK) goto done;
    datamunge_plot_format_value(sqrt(sse / (double)m), 3, a, sizeof a);
    datamunge_text_appendf(&sub, "%s k=%zu: %s", q ? ";" : "", k, a);
  }
  if ((st = datamunge_plot_points(p, grid, m, obs, m, datamunge_text_of("observed"), ink, 4.5)) != DATAMUNGE_OK) goto done;
  if ((st = fpp_set(p, DATAMUNGE_PLOT_TITLE, fpp_format("subject %zu", i + 1))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_text_take(&sub, &s)) != DATAMUNGE_OK) goto done;
  if ((st = fpp_set(p, DATAMUNGE_PLOT_SUBTITLE, s)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("t"))) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("curve value"));
done:
  datamunge_text_buffer_free(&sub);
  return st;
}

datamunge_status datamunge_fda_plot_fpca_reconstruction(datamunge_plot_PlotBuilder* panels, size_t n_panels,
                                                       const double* grid, size_t m, datamunge_cmat_f64 curves,
                                                       const double* mean, size_t n_mean, datamunge_cmat_f64 phi,
                                                       datamunge_cmat_f64 S, const size_t* subjects, size_t n_subjects,
                                                       const size_t* levels, size_t n_levels) {
  const size_t K = phi.cols;
  double* work;
  size_t s;
  datamunge_status st = DATAMUNGE_OK;
  if (curves.cols != m || n_mean != m || phi.rows != m || S.rows != curves.rows || S.cols < K)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_reconstruction: sizes disagree");
  if (n_subjects == 0 || n_levels == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_reconstruction: need subjects and levels");
  if (n_panels != n_subjects)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_reconstruction: one builder per subject");
  if (m > SIZE_MAX / 2 / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_reconstruction: out of memory");
  work = (double*)datamunge_alloc((2 * m + 1) * sizeof *work);
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fpca_reconstruction: out of memory");
  for (s = 0; s < n_subjects && st == DATAMUNGE_OK; ++s) {
    if (subjects[s] >= curves.rows) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fpca_reconstruction: subject out of range");
      break;
    }
    st = fpp_subject(&panels[s], grid, m, curves, mean, phi, S, subjects[s], levels, n_levels, work, work + m);
  }
  datamunge_free(work);
  return st;
}
