/** @file simulation_plots.c
 *  @brief Monte Carlo summary plots: running means and replicated outcomes.
 */
#include <datamunge/stats/simulation_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>

/** @brief pi (std::numbers::pi). */
#define SIM_PI 3.141592653589793238462643383279502884

/** @brief Ink (17, 24, 39). */
static const datamunge_plot_RGB sim_ink = {17, 24, 39, 1.0};

/** @brief @p c with opacity @p a. */
static datamunge_plot_RGB sim_faded(datamunge_plot_RGB c, double a) {
  c.alpha = a;
  return c;
}

/** @brief Out-of-memory error of @p who. */
static datamunge_status sim_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Sets one text of @p p from @p b (the buffer is kept). */
static datamunge_status sim_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                       const datamunge_text_buffer* b, const char* who) {
  if (b->failed) return sim_oom(who);
  return datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
}

/** @brief "<who>: values must be finite" unless every value is finite. */
static datamunge_status sim_check_finite(const double* v, size_t n, const char* who) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (!isfinite(v[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: values must be finite", who);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_running_mean(const double* v, size_t n, double* count, double* mean_out, double* se) {
  double mean = 0, m2 = 0;
  size_t i;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "running_mean: no values");
  DATAMUNGE_TRY(sim_check_finite(v, n, "running_mean"));
  for (i = 0; i < n; ++i) {
    const double k = (double)(i + 1), d = v[i] - mean;
    mean += d / k;
    m2 += d * (v[i] - mean);
    count[i] = k, mean_out[i] = mean, se[i] = i ? sqrt(m2 / (k - 1) / k) : 0.0;
  }
  return DATAMUNGE_OK;
}

/** @brief Sets custom x ticks from log10_ticks(lo, hi). */
static datamunge_status sim_log_x_ticks(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  datamunge_plot_AxisTicks t = {NULL, NULL, 0};
  datamunge_text* labels = NULL;
  datamunge_status st;
  size_t i;
  DATAMUNGE_TRY(datamunge_plot_log10_ticks(lo, hi, &t));
  labels = (datamunge_text*)datamunge_alloc((t.n ? t.n : 1) * sizeof(*labels));
  if (!labels) {
    datamunge_plot_AxisTicks_free(&t);
    return sim_oom("plot_running_mean");
  }
  for (i = 0; i < t.n; ++i) labels[i] = datamunge_text_of(t.labels[i]);
  st = datamunge_plot_x_ticks(p, t.positions, t.n, labels, t.n);
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&t);
  return st;
}

/** @brief Draws the running mean of one series and extends the subtitle and the y range. */
static datamunge_status sim_running_series(datamunge_plot_PlotBuilder* p, size_t k,
                                           const datamunge_stats_SimulationSeries* s,
                                           const datamunge_stats_RunningMeanPlotOptions* o, size_t burn,
                                           datamunge_text_buffer* sub, double* nmax, double* lo, double* hi) {
  const size_t n = s->n_values;
  double *cnt = NULL, *mean = NULL, *se = NULL, *x, *m, *bx, *bl, *bh;
  size_t *idx = NULL, nidx = 0, nx = 0, nb = 0, i, j;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_plot_RGB c;
  if (n > SIZE_MAX / sizeof(double) / 8 - 1) return sim_oom("plot_running_mean");
  /* cnt, mean, se, then x, m, bx, bl, bh (n + 1 each) */
  cnt = (double*)datamunge_alloc((3 * n + 5 * (n + 1)) * sizeof(double));
  idx = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!cnt || !idx) {
    st = sim_oom("plot_running_mean");
    goto done;
  }
  mean = cnt + n, se = mean + n, x = se + n, m = x + n + 1, bx = m + n + 1, bl = bx + n + 1, bh = bl + n + 1;
  if ((st = datamunge_stats_running_mean(s->values, n, cnt, mean, se)) != DATAMUNGE_OK) goto done;
  *nmax = *nmax < (double)n ? (double)n : *nmax;
  /* Thin to at most about 600 points, geometrically spaced on a log axis. */
  for (i = 0; i < n;) {
    size_t step;
    idx[nidx++] = i;
    if (o->log_x) {
      const size_t t = (size_t)((double)(i + 1) * 0.012);
      step = 1 < t ? t : 1;
    } else {
      step = 1 < n / 600 ? n / 600 : 1;
    }
    i += step;
  }
  if (idx[nidx - 1] != n - 1) idx[nidx++] = n - 1;
  for (j = 0; j < nidx; ++j) {
    double xi;
    i = idx[j];
    if (o->log_x && i + 1 < burn) continue; /* nothing is drawn left of the axis */
    xi = o->log_x ? log10(cnt[i]) : cnt[i];
    x[nx] = xi, m[nx] = mean[i], ++nx;
    if (i + 1 >= burn) {
      bx[nb] = xi, bl[nb] = mean[i] - o->z * se[i], bh[nb] = mean[i] + o->z * se[i];
      *lo = bl[nb] < *lo ? bl[nb] : *lo, *hi = *hi < bh[nb] ? bh[nb] : *hi;
      ++nb;
    }
  }
  c = datamunge_plot_class_color(k);
  if ((st = datamunge_plot_ribbon(p, bx, nb, bl, nb, bh, nb, sim_faded(c, 0.18))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_line(p, x, nx, m, nx, s->name, c, 1.6)) != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(sub, "%s", k ? ", " : "");
  datamunge_text_append(sub, s->name);
  datamunge_text_appendf(sub, " %.4g \xc2\xb1 %.2g", mean[n - 1], se[n - 1]);
  if (o->has_truth) {
    size_t in = 0;
    for (i = burn - 1; i < n; ++i) in += fabs(mean[i] - o->truth) <= o->z * se[i];
    datamunge_text_appendf(sub, " (%.0f%%)", 100.0 * (double)in / (double)(n - burn + 1));
  }
done:
  datamunge_free(idx);
  datamunge_free(cnt);
  return st;
}

datamunge_status datamunge_stats_plot_running_mean(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_stats_SimulationSeries* series, size_t n_series,
                                                   const datamunge_stats_RunningMeanPlotOptions* o) {
  static const char who[] = "plot_running_mean";
  datamunge_text_buffer sub = {0};
  double nmax = 0, lo = INFINITY, hi = -INFINITY, pad;
  size_t burn, k;
  datamunge_status st = DATAMUNGE_OK;
  if (n_series == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_running_mean: no series");
  if (!(o->z > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_running_mean: z must be positive");
  burn = o->burn_in < 2 ? 2 : o->burn_in;
  datamunge_text_appendf(&sub, "%s", o->has_truth ? "final \xc2\xb1 se (truth in band): " : "final: ");
  for (k = 0; k < n_series; ++k) {
    if (series[k].n_values < burn) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_running_mean: a series is shorter than the burn-in");
      goto done;
    }
    if ((st = sim_running_series(p, k, &series[k], o, burn, &sub, &nmax, &lo, &hi)) != DATAMUNGE_OK) goto done;
  }
  if (o->has_truth) {
    const double tx[2] = {o->log_x ? log10((double)burn) : 1.0, o->log_x ? log10(nmax) : nmax},
                 ty[2] = {o->truth, o->truth};
    if ((st = datamunge_plot_line(p, tx, 2, ty, 2, datamunge_text_of("truth"), sim_ink, 1.2)) != DATAMUNGE_OK) goto done;
    lo = o->truth < lo ? o->truth : lo, hi = hi < o->truth ? o->truth : hi;
  }
  pad = hi - lo < 1e-12 ? 1e-12 : hi - lo;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.1 * pad, hi + 0.35 * pad)) !=
      DATAMUNGE_OK)
    goto done;
  if (o->log_x) {
    if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), log10((double)burn) - 0.05,
                                                       log10(nmax) + 0.05)) != DATAMUNGE_OK)
      goto done;
    if ((st = sim_log_x_ticks(p, (double)burn, nmax)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title)) != DATAMUNGE_OK) goto done;
  if ((st = sim_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL,
                                    datamunge_text_of(o->log_x ? "draws (log scale)" : "draws"))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->value_label)) != DATAMUNGE_OK) goto done;
  {
    const int w = (int)(8.0 * (double)sub.size); /* room for the subtitle */
    datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), (size_t)(900 < w ? w : 900), 560);
  }
done:
  datamunge_text_buffer_free(&sub);
  return st;
}

/** @brief Largest value of @p v (n > 0). */
static double sim_max(const double* v, size_t n) {
  double m = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (m < v[i]) m = v[i];
  return m;
}

datamunge_status datamunge_stats_plot_replicates(datamunge_plot_PlotBuilder* p,
                                                 const datamunge_stats_SimulationSeries* series, size_t n_series,
                                                 const datamunge_stats_ReplicatePlotOptions* o) {
  static const char who[] = "plot_replicates";
  const size_t bins = o->bins;
  datamunge_text_buffer sub = {0};
  double lo = INFINITY, hi = -INFINITY, w, top = 0;
  double *dens = NULL, *mid, *ex, *ey, *gx, *gy;
  size_t k, i, b;
  datamunge_status st = DATAMUNGE_OK;
  if (n_series == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_replicates: no series");
  if (bins < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_replicates: need at least two bins");
  for (k = 0; k < n_series; ++k) {
    const double* v = series[k].values;
    const size_t n = series[k].n_values;
    double a, bmax;
    if (n < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_replicates: each series needs at least two values");
    DATAMUNGE_TRY(sim_check_finite(v, n, who));
    /* minmax: first smallest, last largest */
    a = v[0], bmax = v[0];
    for (i = 1; i < n; ++i) {
      if (v[i] < a) a = v[i];
      if (!(v[i] < bmax)) bmax = v[i];
    }
    lo = a < lo ? a : lo, hi = hi < bmax ? bmax : hi;
  }
  if (o->has_truth) lo = o->truth < lo ? o->truth : lo, hi = hi < o->truth ? o->truth : hi;
  if (!(hi > lo)) lo -= 0.5, hi += 0.5;
  w = (hi - lo) / (double)bins;
  if (bins > (SIZE_MAX / sizeof(double) - 404) / 6) return sim_oom(who);
  /* dens, mid (bins each), ex, ey (2 bins + 2 each), gx, gy (201 each) */
  dens = (double*)datamunge_alloc((6 * bins + 4 + 402) * sizeof(double));
  if (!dens) return sim_oom(who);
  mid = dens + bins, ex = mid + bins, ey = ex + 2 * bins + 2, gx = ey + 2 * bins + 2, gy = gx + 201;
  for (k = 0; k < n_series; ++k) {
    const double* v = series[k].values;
    const double n = (double)series[k].n_values;
    double mean = 0, ss = 0, mse = 0, sd;
    size_t ne = 0;
    datamunge_plot_RGB c;
    for (i = 0; i < series[k].n_values; ++i) mean += v[i] / n;
    for (i = 0; i < series[k].n_values; ++i) ss += (v[i] - mean) * (v[i] - mean);
    sd = sqrt(ss / (n - 1));
    for (b = 0; b < bins; ++b) dens[b] = 0;
    for (i = 0; i < series[k].n_values; ++i) {
      const size_t j = (size_t)((v[i] - lo) / w);
      dens[j < bins - 1 ? j : bins - 1] += 1 / (n * w);
    }
    for (b = 0; b < bins; ++b) mid[b] = lo + ((double)b + 0.5) * w;
    ex[ne] = lo, ey[ne] = 0, ++ne;
    for (b = 0; b < bins; ++b) {
      ex[ne] = lo + (double)b * w, ey[ne] = dens[b], ++ne;
      ex[ne] = lo + (double)(b + 1) * w, ey[ne] = dens[b], ++ne;
    }
    ex[ne] = hi, ey[ne] = 0, ++ne;
    c = datamunge_plot_class_color(k);
    if ((st = datamunge_plot_bars(p, mid, bins, dens, bins, datamunge_text_of(""), sim_faded(c, 0.2), w)) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_plot_line(p, ex, ne, ey, ne, series[k].name, c, 1.6)) != DATAMUNGE_OK) goto done;
    {
      const double t = sim_max(dens, bins);
      top = top < t ? t : top;
    }
    if (o->normal_fit && sd > 0) {
      int j;
      double t;
      for (j = 0; j <= 200; ++j) {
        const double xg = lo + (hi - lo) * j / 200.0;
        gx[j] = xg, gy[j] = exp(-0.5 * pow((xg - mean) / sd, 2)) / (sd * sqrt(2 * SIM_PI));
      }
      t = sim_max(gy, 201);
      top = top < t ? t : top;
      if ((st = datamunge_plot_line(p, gx, 201, gy, 201, datamunge_text_of(""), sim_faded(c, 0.8), 1.0)) !=
          DATAMUNGE_OK)
        goto done;
    }
    datamunge_text_appendf(&sub, "%s", k ? "; " : "");
    datamunge_text_append(&sub, series[k].name);
    datamunge_text_appendf(&sub, ": mean %.4g, sd %.4g", mean, sd);
    if (o->has_truth) {
      for (i = 0; i < series[k].n_values; ++i) mse += (v[i] - o->truth) * (v[i] - o->truth) / n;
      datamunge_text_appendf(&sub, ", bias %.4g, RMSE %.4g", mean - o->truth, sqrt(mse));
    }
  }
  if (o->has_truth) {
    const double tx[2] = {o->truth, o->truth}, ty[2] = {0, top * 1.05};
    if ((st = datamunge_plot_line(p, tx, 2, ty, 2, datamunge_text_of("truth"), sim_ink, 1.2)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - w, hi + w)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, top * 1.35)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title)) != DATAMUNGE_OK) goto done;
  if ((st = sim_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o->value_label)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("density"));
done:
  datamunge_free(dens);
  datamunge_text_buffer_free(&sub);
  return st;
}
