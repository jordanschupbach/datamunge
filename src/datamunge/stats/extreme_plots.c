/** @file extreme_plots.c
 *  @brief GEV and GPD diagnostics and threshold-choice panels (extreme_plots.h). */

#include <datamunge/stats/extreme_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/stats/gev.h>
#include <datamunge/stats/gpd.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static const datamunge_plot_RGB ex_ink = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_plot_RGB ex_blue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB ex_grey = DATAMUNGE_STATS_PLOT_GREY;
static const datamunge_plot_RGB ex_point = {37, 99, 235, 0.7};
static const datamunge_plot_RGB ex_band = {37, 99, 235, 0.18};
static const datamunge_plot_RGB ex_bar = {191, 219, 254, 1.0};

enum { EX_GRID = 300 };

static datamunge_status ex_nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "extreme_plots: out of memory"); }

static void* ex_array(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : size);
}

static datamunge_status ex_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status ex_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                      datamunge_text_buffer* b) {
  char* s = NULL;
  datamunge_status st;
  if (datamunge_text_take(b, &s) != DATAMUNGE_OK) return ex_nomem();
  st = ex_text(p, f, s);
  datamunge_free(s);
  return st;
}

static void ex_sort(double* v, double* tmp, size_t n) {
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

static double ex_finite_or(double v, double fallback) { return isfinite(v) ? v : fallback; }

/** @brief The fitted model behind four_panels(): GEV (location, scale, shape) or GPD of the
 *         excesses (scale, shape). */
typedef struct ex_model {
  int gpd;
  double location, scale, shape;
} ex_model;

static datamunge_status ex_cdf(const ex_model* m, double x, double* out) {
  return m->gpd ? datamunge_stats_gpd_cdf(x, m->scale, m->shape, out)
                : datamunge_stats_gev_cdf(x, m->location, m->scale, m->shape, out);
}
static datamunge_status ex_quantile(const ex_model* m, double p, double* out) {
  return m->gpd ? datamunge_stats_gpd_quantile(p, m->scale, m->shape, out)
                : datamunge_stats_gev_quantile(p, m->location, m->scale, m->shape, out);
}
static datamunge_status ex_log_pdf(const ex_model* m, double x, double* out) {
  return m->gpd ? datamunge_stats_gpd_log_density(x, m->scale, m->shape, out)
                : datamunge_stats_gev_log_density(x, m->location, m->scale, m->shape, out);
}

/** @brief Inputs of the four shared panels; arrays of the return-level table have nrl rows. */
typedef struct ex_panels_in {
  const double* sorted;
  size_t n;
  const double* lt; /* log10 periods */
  const double* lz; /* levels */
  const double* ll; /* lower limits */
  const double* lu; /* upper limits */
  size_t nrl;
  const double* emp_period;
  const double* emp_level;
  size_t nemp;
  const char* what;
  const char* period_unit;
  datamunge_text_buffer* rl_sub;
} ex_panels_in;

typedef struct ex_panels_work {
  double* pe;
  double* pm;
  double* qm;
  double* et;
  double* ez;
  double* cnt;
  double gx[EX_GRID];
  double gy[EX_GRID];
} ex_panels_work;

static datamunge_status ex_four(datamunge_plot_PlotBuilder* const* panels, const ex_model* m, const ex_panels_in* in,
                                ex_panels_work* w, size_t bins) {
  static const double unit[2] = {0, 1};
  datamunge_plot_PlotBuilder *prob = panels[0], *qq = panels[1], *ret = panels[2], *dens = panels[3];
  const size_t n = in->n;
  const double nd = (double)n;
  double ab[2], ylo, yhi, lo, hi, wd, top = 0, cut;
  size_t i, k, ne = 0;
  datamunge_text_buffer b = {0};
  datamunge_plot_PlotSettings* s;
  for (i = 0; i < n; ++i) {
    w->pe[i] = ((double)i + 1) / (nd + 1);
    DATAMUNGE_TRY(ex_cdf(m, in->sorted[i], &w->pm[i]));
    DATAMUNGE_TRY(ex_quantile(m, w->pe[i], &w->qm[i]));
  }
  DATAMUNGE_TRY(datamunge_plot_line(prob, unit, 2, unit, 2, datamunge_text_of(""), ex_grey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_points(prob, w->pe, n, w->pm, n, datamunge_text_of(""), ex_point, 4));
  DATAMUNGE_TRY(ex_text(prob, DATAMUNGE_PLOT_TITLE, "Probability plot"));
  DATAMUNGE_TRY(ex_text(prob, DATAMUNGE_PLOT_SUBTITLE, "model CDF at the sorted data, i/(n+1)"));
  DATAMUNGE_TRY(ex_text(prob, DATAMUNGE_PLOT_X_LABEL, "Empirical"));
  DATAMUNGE_TRY(ex_text(prob, DATAMUNGE_PLOT_Y_LABEL, "Model"));
  s = datamunge_plot_settings(prob);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, 0, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, 0, 1));
  ab[0] = in->sorted[0] < w->qm[0] ? in->sorted[0] : w->qm[0];
  ab[1] = w->qm[n - 1] < in->sorted[n - 1] ? in->sorted[n - 1] : w->qm[n - 1];
  DATAMUNGE_TRY(datamunge_plot_line(qq, ab, 2, ab, 2, datamunge_text_of(""), ex_grey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_points(qq, w->qm, n, in->sorted, n, datamunge_text_of(""), ex_point, 4));
  DATAMUNGE_TRY(ex_text(qq, DATAMUNGE_PLOT_TITLE, "Quantile plot"));
  datamunge_text_appendf(&b, "sorted %s against model quantiles", in->what);
  DATAMUNGE_TRY(ex_set_buffer(qq, DATAMUNGE_PLOT_SUBTITLE, &b));
  DATAMUNGE_TRY(ex_text(qq, DATAMUNGE_PLOT_X_LABEL, "Model"));
  DATAMUNGE_TRY(ex_text(qq, DATAMUNGE_PLOT_Y_LABEL, "Empirical"));
  /* Return levels. */
  DATAMUNGE_TRY(datamunge_plot_ribbon(ret, in->lt, in->nrl, in->ll, in->nrl, in->lu, in->nrl, ex_band));
  DATAMUNGE_TRY(datamunge_plot_line(ret, in->lt, in->nrl, in->lz, in->nrl, datamunge_text_of("fitted level"), ex_blue, 2.2));
  cut = pow(10.0, in->lt[0] - 0.3);
  for (i = 0; i < in->nemp; ++i)
    if (in->emp_period[i] >= cut && in->emp_period[i] > 0)
      w->et[ne] = log10(in->emp_period[i]), w->ez[ne] = in->emp_level[i], ++ne;
  if (ne > 0) DATAMUNGE_TRY(datamunge_plot_points(ret, w->et, ne, w->ez, ne, datamunge_text_of("data"), ex_ink, 3.5));
  ylo = in->ll[0], yhi = in->lu[0];
  for (k = 1; k < in->nrl; ++k) {
    if (in->ll[k] < ylo) ylo = in->ll[k];
    if (yhi < in->lu[k]) yhi = in->lu[k];
  }
  for (i = 0; i < ne; ++i) {
    ylo = w->ez[i] < ylo ? w->ez[i] : ylo;
    yhi = yhi < w->ez[i] ? w->ez[i] : yhi;
  }
  DATAMUNGE_TRY(ex_text(ret, DATAMUNGE_PLOT_TITLE, "Return levels"));
  DATAMUNGE_TRY(ex_set_buffer(ret, DATAMUNGE_PLOT_SUBTITLE, in->rl_sub));
  datamunge_text_appendf(&b, "log10 return period (%s)", in->period_unit);
  DATAMUNGE_TRY(ex_set_buffer(ret, DATAMUNGE_PLOT_X_LABEL, &b));
  DATAMUNGE_TRY(ex_text(ret, DATAMUNGE_PLOT_Y_LABEL, "Return level"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(ret), ylo - 0.05 * (yhi - ylo),
                                                         yhi + 0.2 * (yhi - ylo)));
  /* Density over a histogram. */
  lo = in->sorted[0], hi = in->sorted[n - 1], wd = (hi - lo) / (double)bins;
  for (k = 0; k < bins; ++k) w->cnt[k] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t c = (size_t)((in->sorted[i] - lo) / wd);
    w->cnt[bins - 1 < c ? bins - 1 : c] += 1;
  }
  for (k = 0; k < bins; ++k) {
    const double x0 = lo + wd * (double)k, x1 = x0 + wd, h = w->cnt[k] / (nd * wd);
    if (h > 0) {
      const double px[4] = {x0, x1, x1, x0}, py[4] = {0, 0, h, h};
      DATAMUNGE_TRY(datamunge_plot_polygon(dens, px, 4, py, 4, ex_bar, true));
    }
    top = top < h ? h : top;
  }
  datamunge_stats_detail_linspace(lo - 0.05 * (hi - lo), hi + 0.1 * (hi - lo), EX_GRID, w->gx);
  for (k = 0; k < EX_GRID; ++k) {
    double lp = 0, d;
    DATAMUNGE_TRY(ex_log_pdf(m, w->gx[k], &lp));
    d = exp(lp);
    w->gy[k] = isfinite(d) ? d : 0.0;
    if (isfinite(d)) top = top < d ? d : top;
  }
  DATAMUNGE_TRY(datamunge_plot_line(dens, w->gx, EX_GRID, w->gy, EX_GRID, datamunge_text_of(""), ex_blue, 2.2));
  DATAMUNGE_TRY(ex_text(dens, DATAMUNGE_PLOT_TITLE, "Density"));
  datamunge_text_appendf(&b, "fitted density over a histogram of %zu %s", n, in->what);
  DATAMUNGE_TRY(ex_set_buffer(dens, DATAMUNGE_PLOT_SUBTITLE, &b));
  DATAMUNGE_TRY(ex_text(dens, DATAMUNGE_PLOT_X_LABEL, in->what));
  DATAMUNGE_TRY(ex_text(dens, DATAMUNGE_PLOT_Y_LABEL, "Density"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(dens), 0, top * 1.15);
}

/** @brief Runs the four panels with a workspace for @p in. */
static datamunge_status ex_four_panels(datamunge_plot_PlotBuilder* const* panels, const ex_model* m,
                                       const ex_panels_in* in) {
  const double nd = (double)in->n;
  size_t bins = (size_t)ceil(log2(nd)) + 1;
  ex_panels_work* w;
  datamunge_status st;
  if (bins < 5) bins = 5;
  w = (ex_panels_work*)datamunge_alloc(sizeof(ex_panels_work));
  if (!w) return ex_nomem();
  w->pe = (double*)ex_array(in->n, sizeof(double));
  w->pm = (double*)ex_array(in->n, sizeof(double));
  w->qm = (double*)ex_array(in->n, sizeof(double));
  w->et = (double*)ex_array(in->nemp, sizeof(double));
  w->ez = (double*)ex_array(in->nemp, sizeof(double));
  w->cnt = (double*)ex_array(bins, sizeof(double));
  st = w->pe && w->pm && w->qm && w->et && w->ez && w->cnt ? ex_four(panels, m, in, w, bins) : ex_nomem();
  datamunge_free(w->pe);
  datamunge_free(w->pm);
  datamunge_free(w->qm);
  datamunge_free(w->et);
  datamunge_free(w->ez);
  datamunge_free(w->cnt);
  datamunge_free(w);
  return st;
}

/** @brief Return-level table and the sorted periods (4 arrays of np values plus a sort buffer). */
typedef struct ex_rl {
  double* t;
  double* lt;
  double* lz;
  double* ll;
  double* lu;
  double* tmp;
} ex_rl;

static void ex_rl_free(ex_rl* r) {
  datamunge_free(r->t);
  datamunge_free(r->lt);
  datamunge_free(r->lz);
  datamunge_free(r->ll);
  datamunge_free(r->lu);
  datamunge_free(r->tmp);
}

static datamunge_status ex_rl_alloc(ex_rl* r, const double* periods, size_t np) {
  r->t = (double*)ex_array(np, sizeof(double));
  r->lt = (double*)ex_array(np, sizeof(double));
  r->lz = (double*)ex_array(np, sizeof(double));
  r->ll = (double*)ex_array(np, sizeof(double));
  r->lu = (double*)ex_array(np, sizeof(double));
  r->tmp = (double*)ex_array(np, sizeof(double));
  if (!r->t || !r->lt || !r->lz || !r->ll || !r->lu || !r->tmp) {
    ex_rl_free(r);
    return ex_nomem();
  }
  memcpy(r->t, periods, np * sizeof(double));
  ex_sort(r->t, r->tmp, np);
  return DATAMUNGE_OK;
}

static datamunge_status ex_gev(datamunge_plot_PlotBuilder* const* panels, double location, double scale, double shape,
                               double log_likelihood, datamunge_cmat_f64 covariance, const double* maxima, size_t n,
                               size_t np, double confidence, ex_rl* r, double* sorted, double* ep) {
  ex_model m;
  ex_panels_in in;
  datamunge_text_buffer sub = {0};
  size_t i, fallback = 0;
  datamunge_status st;
  for (i = 0; i < np; ++i) {
    datamunge_stats_GevReturnLevel q;
    DATAMUNGE_TRY(datamunge_stats_gev_return_level(location, scale, shape, log_likelihood, covariance, maxima, n,
                                                   r->t[i], confidence, &q));
    fallback += !isfinite(q.profile_lower) || !isfinite(q.profile_upper);
    r->lt[i] = log10(r->t[i]), r->lz[i] = q.level;
    r->ll[i] = ex_finite_or(q.profile_lower, q.wald_lower), r->lu[i] = ex_finite_or(q.profile_upper, q.wald_upper);
  }
  for (i = 0; i < n; ++i) ep[i] = 1 / (1 - ((double)i + 1) / ((double)n + 1));
  datamunge_text_appendf(&sub, "ξ = %.3g; %g%% profile intervals", shape, 100 * confidence);
  if (fallback) datamunge_text_appendf(&sub, " (%zu Wald)", fallback);
  m.gpd = 0, m.location = location, m.scale = scale, m.shape = shape;
  in.sorted = sorted, in.n = n, in.lt = r->lt, in.lz = r->lz, in.ll = r->ll, in.lu = r->lu, in.nrl = np;
  in.emp_period = ep, in.emp_level = sorted, in.nemp = n, in.what = "maxima", in.period_unit = "blocks";
  in.rl_sub = &sub;
  st = ex_four_panels(panels, &m, &in);
  datamunge_text_buffer_free(&sub);
  return st;
}

datamunge_status datamunge_stats_plot_gev_diagnostics(datamunge_plot_PlotBuilder* const* panels, double location,
                                                      double scale, double shape, double log_likelihood,
                                                      datamunge_cmat_f64 covariance, const double* maxima, size_t n,
                                                      const double* periods, size_t n_periods, double confidence) {
  ex_rl r;
  double *sorted, *tmp, *ep;
  size_t i;
  datamunge_status st;
  if (n < 5) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gev_diagnostics: need at least 5 maxima");
  if (n_periods == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gev_diagnostics: need return periods");
  for (i = 0; i < n_periods; ++i)
    if (!(periods[i] > 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gev_diagnostics: return periods must exceed 1");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gev_diagnostics: confidence must lie in (0, 1)");
  sorted = (double*)ex_array(n, sizeof(double));
  tmp = (double*)ex_array(n, sizeof(double));
  ep = (double*)ex_array(n, sizeof(double));
  if (!sorted || !tmp || !ep) {
    st = ex_nomem();
  } else {
    memcpy(sorted, maxima, n * sizeof(double));
    ex_sort(sorted, tmp, n);
    st = ex_rl_alloc(&r, periods, n_periods);
    if (st == DATAMUNGE_OK) {
      st = ex_gev(panels, location, scale, shape, log_likelihood, covariance, maxima, n, n_periods, confidence, &r,
                  sorted, ep);
      ex_rl_free(&r);
    }
  }
  datamunge_free(sorted);
  datamunge_free(tmp);
  datamunge_free(ep);
  return st;
}

static datamunge_status ex_gpd(datamunge_plot_PlotBuilder* const* panels, const datamunge_stats_GpdFit* fit,
                               const double* data, size_t n, double per_period, size_t np, double confidence,
                               double extremal_index, ex_rl* r, double* excess, double* above, size_t k, double* ep) {
  ex_model m;
  ex_panels_in in;
  datamunge_text_buffer sub = {0};
  size_t i, fallback = 0;
  datamunge_status st;
  for (i = 0; i < np; ++i) {
    datamunge_stats_GpdReturnLevel q;
    DATAMUNGE_TRY(datamunge_stats_gpd_return_level(fit, data, n, r->t[i], per_period, confidence, extremal_index, &q));
    fallback += !isfinite(q.profile_lower) || !isfinite(q.profile_upper);
    r->lt[i] = log10(r->t[i]), r->lz[i] = q.level;
    r->ll[i] = ex_finite_or(q.profile_lower, q.wald_lower), r->lu[i] = ex_finite_or(q.profile_upper, q.wald_upper);
  }
  for (i = 0; i < k; ++i) ep[i] = ((double)n + 1) / (((double)k - (double)i) * per_period);
  datamunge_text_appendf(&sub, "u = %.3g, ξ = %.3g; %g%% profile intervals", fit->threshold, fit->shape,
                         100 * confidence);
  if (fallback) datamunge_text_appendf(&sub, " (%zu Wald)", fallback);
  m.gpd = 1, m.location = 0, m.scale = fit->scale, m.shape = fit->shape;
  in.sorted = excess, in.n = k, in.lt = r->lt, in.lz = r->lz, in.ll = r->ll, in.lu = r->lu, in.nrl = np;
  in.emp_period = ep, in.emp_level = above, in.nemp = k, in.what = "excesses", in.period_unit = "periods";
  in.rl_sub = &sub;
  st = ex_four_panels(panels, &m, &in);
  datamunge_text_buffer_free(&sub);
  return st;
}

datamunge_status datamunge_stats_plot_gpd_diagnostics(datamunge_plot_PlotBuilder* const* panels,
                                                      const datamunge_stats_GpdFit* fit, const double* data, size_t n,
                                                      double per_period, const double* periods, size_t n_periods,
                                                      double confidence, double extremal_index) {
  ex_rl r;
  double *excess, *above, *tmp, *ep;
  size_t i, k = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!(per_period > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gpd_diagnostics: per_period must be positive");
  if (n_periods == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gpd_diagnostics: need return periods");
  for (i = 0; i < n_periods; ++i)
    if (!(periods[i] > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gpd_diagnostics: return periods must be positive");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gpd_diagnostics: confidence must lie in (0, 1)");
  excess = (double*)ex_array(n, sizeof(double));
  above = (double*)ex_array(n, sizeof(double));
  tmp = (double*)ex_array(n, sizeof(double));
  ep = (double*)ex_array(n, sizeof(double));
  if (!excess || !above || !tmp || !ep) st = ex_nomem();
  if (st == DATAMUNGE_OK) {
    for (i = 0; i < n; ++i)
      if (data[i] > fit->threshold) excess[k] = data[i] - fit->threshold, above[k] = data[i], ++k;
    if (k < 5) st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gpd_diagnostics: need at least 5 exceedances");
  }
  if (st == DATAMUNGE_OK) {
    ex_sort(excess, tmp, k);
    ex_sort(above, tmp, k);
    st = ex_rl_alloc(&r, periods, n_periods);
    if (st == DATAMUNGE_OK) {
      st = ex_gpd(panels, fit, data, n, per_period, n_periods, confidence, extremal_index, &r, excess, above, k, ep);
      ex_rl_free(&r);
    }
  }
  datamunge_free(excess);
  datamunge_free(above);
  datamunge_free(tmp);
  datamunge_free(ep);
  return st;
}

/* ------------------------------------------------------------------ threshold choice */

static datamunge_status ex_panel(datamunge_plot_PlotBuilder* p, const double* x, const double* y, const double* lo,
                                 const double* hi, size_t n, const char* title, const char* sub, const char* ylab) {
  if (n >= 2) {
    DATAMUNGE_TRY(datamunge_plot_ribbon(p, x, n, lo, n, hi, n, ex_band));
    DATAMUNGE_TRY(datamunge_plot_line(p, x, n, y, n, datamunge_text_of(""), ex_blue, 2.2));
    DATAMUNGE_TRY(datamunge_plot_points(p, x, n, y, n, datamunge_text_of(""), ex_blue, 3.5));
  }
  DATAMUNGE_TRY(ex_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(ex_text(p, DATAMUNGE_PLOT_SUBTITLE, sub));
  DATAMUNGE_TRY(ex_text(p, DATAMUNGE_PLOT_X_LABEL, "Threshold u"));
  return ex_text(p, DATAMUNGE_PLOT_Y_LABEL, ylab);
}

datamunge_status datamunge_stats_plot_threshold_choice(datamunge_plot_PlotBuilder* const* panels,
                                                       const datamunge_stats_ThresholdDiagnostic* d, size_t n) {
  double* v;
  double *u, *m, *ml, *mu, *su, *sh, *shl, *shu, *sc, *scl, *scu;
  size_t i, ns = 0;
  datamunge_status st;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_threshold_choice: need at least two thresholds");
  v = (double*)ex_array(n, 11 * sizeof(double));
  if (!v) return ex_nomem();
  u = v, m = v + n, ml = v + 2 * n, mu = v + 3 * n, su = v + 4 * n, sh = v + 5 * n, shl = v + 6 * n, shu = v + 7 * n;
  sc = v + 8 * n, scl = v + 9 * n, scu = v + 10 * n;
  for (i = 0; i < n; ++i) {
    u[i] = d[i].threshold, m[i] = d[i].mean_excess, ml[i] = d[i].mean_excess_lower, mu[i] = d[i].mean_excess_upper;
    if (isfinite(d[i].shape)) {
      su[ns] = d[i].threshold, sh[ns] = d[i].shape, shl[ns] = d[i].shape_lower, shu[ns] = d[i].shape_upper;
      sc[ns] = d[i].modified_scale, scl[ns] = d[i].modified_scale_lower, scu[ns] = d[i].modified_scale_upper;
      ++ns;
    }
  }
  st = ex_panel(panels[0], u, m, ml, mu, n, "Mean residual life", "linear above a valid threshold", "Mean excess");
  if (st == DATAMUNGE_OK)
    st = ex_panel(panels[1], su, sh, shl, shu, ns, "Shape stability", "constant above a valid threshold", "ξ(u)");
  if (st == DATAMUNGE_OK)
    st = ex_panel(panels[2], su, sc, scl, scu, ns, "Modified scale stability", "σ* = σ(u) − ξu, constant above it",
                  "σ*");
  datamunge_free(v);
  return st;
}
