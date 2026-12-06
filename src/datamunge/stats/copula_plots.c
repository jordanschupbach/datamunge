/** @file copula_plots.c
 *  @brief Pseudo-observation, density-contour and tail-dependence figures for copulas
 *         (copula_plots.h). */

#include <datamunge/stats/copula_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/polychoric.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <string.h>

static const datamunge_plot_RGB cq_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB cq_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB cq_red = DATAMUNGE_STATS_PLOT_RED;
static const datamunge_plot_RGB cq_grey = DATAMUNGE_STATS_PLOT_GREY;

enum { CQ_GRID = 91, CQ_QS = 50 };

static datamunge_status cq_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "copula_plots: out of memory"); }

static double cq_at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

static datamunge_plot_RGB cq_faded(datamunge_plot_RGB c, double a) {
  c.alpha = a;
  return c;
}

static datamunge_status cq_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status cq_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return cq_nomem();
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

static datamunge_status cq_check_pair(datamunge_cmat_f64 u, size_t i, size_t j, const char* who) {
  size_t r, c;
  if (i >= u.cols || j >= u.cols || i == j)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need two distinct columns", who);
  for (r = 0; r < u.rows; ++r)
    for (c = 0; c < u.cols; ++c) {
      const double v = cq_at(u, r, c);
      if (!(v > 0 && v < 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: pseudo-observations must lie in (0, 1)", who);
    }
  return DATAMUNGE_OK;
}

static datamunge_status cq_check_fit(const datamunge_stats_CopulaPlotFit* fit, size_t d, const char* who) {
  if (fit->correlation.rows != d || fit->correlation.cols != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: the fit's dimension differs from the data", who);
  return DATAMUNGE_OK;
}

static void cq_pair_correlation(const datamunge_stats_CopulaPlotFit* fit, size_t i, size_t j, double out[4]) {
  const double r = cq_at(fit->correlation, i, j);
  out[0] = 1, out[1] = r, out[2] = r, out[3] = 1;
}

static void cq_fit_name(datamunge_text_buffer* b, const datamunge_stats_CopulaPlotFit* fit) {
  if (fit->family == DATAMUNGE_STATS_COPULA_GAUSSIAN)
    datamunge_text_appendf(b, "Gaussian copula");
  else
    datamunge_text_appendf(b, "t copula (ν = %.1f)", fit->df);
}

/* ------------------------------------------------------------------ copula fit */

typedef struct cq_fit_work {
  double* a;
  double* b;
  double* za;
  double* zb;
  double grid[CQ_GRID];
  double dens[CQ_GRID * CQ_GRID];
  datamunge_cvec_f64 rows[CQ_GRID];
} cq_fit_work;

static datamunge_status cq_copula_fit(datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 u,
                                      const datamunge_stats_CopulaPlotFit* fit, size_t first, size_t second,
                                      datamunge_text first_name, datamunge_text second_name, cq_fit_work* w) {
  static const double levels[5] = {0.02, 0.1, 0.3, 0.6, 0.9};
  datamunge_plot_PlotBuilder *left = panels[0], *right = panels[1];
  const size_t n = u.rows;
  const double alpha = n > 500 ? 0.3 : 0.55;
  double r2[4], peak = 0;
  size_t r, xi, yi, k;
  datamunge_text_buffer b = {0};
  datamunge_plot_PlotSettings* s;
  for (r = 0; r < n; ++r) {
    w->a[r] = cq_at(u, r, first), w->b[r] = cq_at(u, r, second);
    DATAMUNGE_TRY(datamunge_random_normal_quantile(w->a[r], 0.0, 1.0, &w->za[r]));
    DATAMUNGE_TRY(datamunge_random_normal_quantile(w->b[r], 0.0, 1.0, &w->zb[r]));
  }
  DATAMUNGE_TRY(datamunge_plot_points(left, w->a, n, w->b, n, datamunge_text_of(""), cq_faded(cq_blue, alpha), 3.5));
  s = datamunge_plot_settings(left);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, 0, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  DATAMUNGE_TRY(cq_text(left, DATAMUNGE_PLOT_TITLE, "Pseudo-observations"));
  DATAMUNGE_TRY(cq_text(left, DATAMUNGE_PLOT_SUBTITLE, "ranks / (n + 1): the empirical copula"));
  DATAMUNGE_TRY(datamunge_plot_set_text(left, DATAMUNGE_PLOT_X_LABEL, first_name));
  DATAMUNGE_TRY(datamunge_plot_set_text(left, DATAMUNGE_PLOT_Y_LABEL, second_name));
  cq_pair_correlation(fit, first, second, r2);
  datamunge_stats_detail_linspace(-3.6, 3.6, CQ_GRID, w->grid);
  for (yi = 0; yi < CQ_GRID; ++yi)
    for (xi = 0; xi < CQ_GRID; ++xi) {
      const double x = w->grid[xi], y = w->grid[yi];
      double uv[2], lc, px, py, d;
      DATAMUNGE_TRY(datamunge_random_normal_cdf(x, 0.0, 1.0, &uv[0]));
      DATAMUNGE_TRY(datamunge_random_normal_cdf(y, 0.0, 1.0, &uv[1]));
      DATAMUNGE_TRY(datamunge_stats_copula_log_density(uv, 2, datamunge_cmat_f64_of(r2, 2, 2), fit->family, fit->df,
                                                       &lc));
      DATAMUNGE_TRY(datamunge_random_normal_pdf(x, 0.0, 1.0, &px));
      DATAMUNGE_TRY(datamunge_random_normal_pdf(y, 0.0, 1.0, &py));
      d = exp(lc) * px * py;
      w->dens[yi * CQ_GRID + xi] = d;
      peak = peak < d ? d : peak;
    }
  for (yi = 0; yi < CQ_GRID; ++yi) w->rows[yi] = datamunge_cvec_f64_of(w->dens + yi * CQ_GRID, CQ_GRID);
  DATAMUNGE_TRY(datamunge_plot_points(right, w->za, n, w->zb, n, datamunge_text_of(""), cq_faded(cq_blue, alpha), 3.5));
  for (k = 0; k < 5; ++k)
    DATAMUNGE_TRY(datamunge_plot_contour(right, w->grid, CQ_GRID, w->grid, CQ_GRID, w->rows, CQ_GRID, levels[k] * peak,
                                         cq_red, 1.4));
  s = datamunge_plot_settings(right);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, -3.6, 3.6));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, -3.6, 3.6));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(s, 1.0));
  DATAMUNGE_TRY(cq_text(right, DATAMUNGE_PLOT_TITLE, "Normal scores"));
  datamunge_text_appendf(&b, "contours: fitted ");
  cq_fit_name(&b, fit);
  datamunge_text_appendf(&b, " density, ρ = %.2f", cq_at(fit->correlation, first, second));
  DATAMUNGE_TRY(cq_set_buffer(right, DATAMUNGE_PLOT_SUBTITLE, &b));
  datamunge_text_append(&b, datamunge_text_of("Normal score, "));
  datamunge_text_append(&b, first_name);
  DATAMUNGE_TRY(cq_set_buffer(right, DATAMUNGE_PLOT_X_LABEL, &b));
  datamunge_text_append(&b, datamunge_text_of("Normal score, "));
  datamunge_text_append(&b, second_name);
  return cq_set_buffer(right, DATAMUNGE_PLOT_Y_LABEL, &b);
}

datamunge_status datamunge_stats_plot_copula_fit(datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 u,
                                                 const datamunge_stats_CopulaPlotFit* fit, size_t first, size_t second,
                                                 datamunge_text first_name, datamunge_text second_name) {
  const size_t n = u.rows;
  cq_fit_work* w;
  datamunge_status st;
  DATAMUNGE_TRY(cq_check_pair(u, first, second, "plot_copula_fit"));
  DATAMUNGE_TRY(cq_check_fit(fit, u.cols, "plot_copula_fit"));
  w = (cq_fit_work*)datamunge_alloc(sizeof(cq_fit_work));
  if (!w) return cq_nomem();
  w->a = w->b = w->za = w->zb = NULL;
  if (n <= SIZE_MAX / sizeof(double)) {
    const size_t bytes = n ? n * sizeof(double) : sizeof(double);
    w->a = (double*)datamunge_alloc(bytes);
    w->b = (double*)datamunge_alloc(bytes);
    w->za = (double*)datamunge_alloc(bytes);
    w->zb = (double*)datamunge_alloc(bytes);
  }
  st = w->a && w->b && w->za && w->zb ? cq_copula_fit(panels, u, fit, first, second, first_name, second_name, w)
                                       : cq_nomem();
  datamunge_free(w->a);
  datamunge_free(w->b);
  datamunge_free(w->za);
  datamunge_free(w->zb);
  datamunge_free(w);
  return st;
}

/* ------------------------------------------------------------------ tail dependence */

typedef struct cq_tail_work {
  double* x;
  double* y;
  double* sim;
  double qs[CQ_QS];
  double chi[CQ_QS];
  double se[CQ_QS];
  double qx[CQ_QS];
  double cy[CQ_QS];
  double lo[CQ_QS];
  double hi[CQ_QS];
  double px[2 * CQ_QS];
  double py[2 * CQ_QS];
  double fc[CQ_QS];
} cq_tail_work;

static double cq_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Empirical chi(q) and its standard error over the grid of q. */
static void cq_chi_curve(const double* x, const double* y, size_t n, int upper, cq_tail_work* w) {
  size_t k, r;
  for (k = 0; k < CQ_QS; ++k) {
    const double q = w->qs[k], v = 1 - q, nd = (double)n;
    double count = 0, joint_tail = 0, p, t, var;
    for (r = 0; r < n; ++r) {
      count += upper ? (x[r] <= v && y[r] <= v) : (x[r] > q && y[r] > q);
      joint_tail += upper ? (x[r] > v && y[r] > v) : (x[r] <= q && y[r] <= q);
    }
    p = count / nd, t = joint_tail / nd;
    w->chi[k] = 2 - log(p) / log(v);
    var = t * (1 - t) < 1.0 / nd ? 1.0 / nd : t * (1 - t);
    w->se[k] = sqrt(var / nd) / (p * fabs(log(v)));
  }
}

static datamunge_status cq_tail_side(datamunge_plot_PlotBuilder* p, int upper, size_t n,
                                     const datamunge_stats_CopulaPlotFit* fits, size_t n_fits, size_t first,
                                     size_t second, size_t simulations, uint64_t seed, cq_tail_work* w) {
  size_t k, nq = 0, f, i;
  datamunge_text_buffer b = {0};
  datamunge_plot_PlotSettings* s;
  cq_chi_curve(w->x, w->y, n, upper, w);
  for (k = 0; k < CQ_QS; ++k) {
    if (w->qs[k] * (double)n < 10) continue;
    w->qx[nq] = w->qs[k], w->cy[nq] = w->chi[k];
    w->lo[nq] = cq_clamp(w->chi[k] - 1.96 * w->se[k], -0.05, 1.0);
    w->hi[nq] = cq_clamp(w->chi[k] + 1.96 * w->se[k], -0.05, 1.0);
    ++nq;
  }
  for (i = 0; i < nq; ++i) {
    w->px[i] = w->qx[i], w->py[i] = w->hi[i];
    w->px[nq + i] = w->qx[nq - 1 - i], w->py[nq + i] = w->lo[nq - 1 - i];
  }
  DATAMUNGE_TRY(datamunge_plot_polygon(p, w->px, 2 * nq, w->py, 2 * nq, cq_faded(cq_grey, 0.25), true));
  DATAMUNGE_TRY(datamunge_plot_points(p, w->qx, nq, w->cy, nq, datamunge_text_of("data (95% band)"), cq_ink, 3.5));
  for (f = 0; f < n_fits; ++f) {
    const datamunge_stats_CopulaPlotFit* fit = &fits[f];
    const double rho = cq_at(fit->correlation, first, second);
    const int gaussian = fit->family == DATAMUNGE_STATS_COPULA_GAUSSIAN;
    datamunge_plot_RGB color = datamunge_plot_class_color(f);
    datamunge_status st = DATAMUNGE_OK;
    if (!gaussian) {
      double r2[4];
      cq_pair_correlation(fit, first, second, r2);
      DATAMUNGE_TRY(datamunge_stats_simulate_copula(datamunge_cmat_f64_of(r2, 2, 2), fit->family, fit->df, 0,
                                                    seed + f, NULL));
      w->sim = simulations <= SIZE_MAX / (2 * sizeof(double))
                   ? (double*)datamunge_alloc(simulations ? simulations * 2 * sizeof(double) : sizeof(double))
                   : NULL;
      if (!w->sim) return cq_nomem();
      st = datamunge_stats_simulate_copula(datamunge_cmat_f64_of(r2, 2, 2), fit->family, fit->df, simulations,
                                           seed + f, w->sim);
      if (st != DATAMUNGE_OK) {
        datamunge_free(w->sim);
        w->sim = NULL;
        return st;
      }
    }
    for (k = 0; k < CQ_QS && st == DATAMUNGE_OK; ++k) {
      const double q = w->qs[k];
      double c = 0;
      if (gaussian) {
        double z = 0;
        st = datamunge_random_normal_quantile(q, 0.0, 1.0, &z);
        if (st == DATAMUNGE_OK) st = datamunge_stats_bivariate_normal_cdf(z, z, rho, &c);
      } else {
        double count = 0;
        size_t r;
        for (r = 0; r < simulations; ++r) {
          const double s0 = w->sim[2 * r], s1 = w->sim[2 * r + 1];
          count += (s0 <= q && s1 <= q) + (s0 > 1 - q && s1 > 1 - q);
        }
        c = count / (2.0 * (double)simulations);
      }
      w->fc[k] = 2 - log(1 - 2 * q + c) / log(1 - q);
    }
    datamunge_free(w->sim);
    w->sim = NULL;
    DATAMUNGE_TRY(st);
    cq_fit_name(&b, fit);
    {
      char* name = NULL;
      if (datamunge_text_take(&b, &name) != DATAMUNGE_OK) return cq_nomem();
      st = datamunge_plot_line(p, w->qs, CQ_QS, w->fc, CQ_QS, datamunge_text_n(name, strlen(name)), color, 2.0);
      datamunge_free(name);
      DATAMUNGE_TRY(st);
    }
    if (fit->family == DATAMUNGE_STATS_COPULA_STUDENT_T) {
      const datamunge_cmat_f64 td = fit->tail_dependence;
      const double lambda = first < td.rows && second < td.cols ? cq_at(td, first, second) : NAN;
      DATAMUNGE_TRY(datamunge_plot_abline(p, lambda, 0.0, cq_faded(color, 0.6), 1.2));
    }
  }
  s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, 0.5));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, -0.05, 1.0));
  DATAMUNGE_TRY(cq_text(p, DATAMUNGE_PLOT_TITLE, upper ? "Upper tail" : "Lower tail"));
  DATAMUNGE_TRY(cq_text(p, DATAMUNGE_PLOT_SUBTITLE, upper ? "χ(q) = 2 − log C(1−q, 1−q) / log(1−q)"
                                                          : "χ(q) = 2 − log P(both > q) / log(1−q)"));
  DATAMUNGE_TRY(cq_text(p, DATAMUNGE_PLOT_X_LABEL, "Tail probability q"));
  return cq_text(p, DATAMUNGE_PLOT_Y_LABEL, "χ(q)");
}

datamunge_status datamunge_stats_plot_tail_dependence(datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 u,
                                                      const datamunge_stats_CopulaPlotFit* fits, size_t n_fits,
                                                      size_t first, size_t second, size_t simulations, uint64_t seed) {
  const size_t n = u.rows;
  cq_tail_work* w;
  size_t f, r;
  int side;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(cq_check_pair(u, first, second, "plot_tail_dependence"));
  if (n_fits == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tail_dependence: need at least one fitted copula");
  for (f = 0; f < n_fits; ++f) DATAMUNGE_TRY(cq_check_fit(&fits[f], u.cols, "plot_tail_dependence"));
  if (n < 20) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tail_dependence: need at least 20 rows");
  w = (cq_tail_work*)datamunge_alloc(sizeof(cq_tail_work));
  if (!w) return cq_nomem();
  w->sim = NULL;
  w->x = n <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(n * sizeof(double)) : NULL;
  w->y = n <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(n * sizeof(double)) : NULL;
  if (!w->x || !w->y) st = cq_nomem();
  if (st == DATAMUNGE_OK) {
    datamunge_stats_detail_linspace(0.01, 0.5, CQ_QS, w->qs);
    for (r = 0; r < n; ++r) w->x[r] = cq_at(u, r, first), w->y[r] = cq_at(u, r, second);
    for (side = 0; side < 2 && st == DATAMUNGE_OK; ++side)
      st = cq_tail_side(panels[side], side == 1, n, fits, n_fits, first, second, simulations, seed, w);
  }
  datamunge_free(w->x);
  datamunge_free(w->y);
  datamunge_free(w);
  return st;
}
