/** @file training_plots.c
 *  @brief Training and validation curves with the selected epoch, schedules and the range test.
 */
#include <datamunge/stats/training_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>

/** @brief Plot colours. */
static const datamunge_plot_RGB tr_slate = {148, 163, 184, 1.0}, tr_blue = {37, 99, 235, 1.0},
                                tr_red = {220, 38, 38, 1.0}, tr_green = {22, 163, 74, 1.0};

/** @brief Out-of-memory error. */
static datamunge_status tr_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Appends format_value(v, 4). */
static void tr_fv(datamunge_text_buffer* b, double v) {
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(v, 4, buf, sizeof buf);
  datamunge_text_append(b, datamunge_text_of(buf));
}

/** @brief Sets one text of @p p from @p b and empties @p b. */
static datamunge_status tr_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b, const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return tr_oom(who);
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Checks that the epoch labels (if any) number @p n. */
static datamunge_status tr_check_labels(size_t n, size_t n_epochs) {
  if (n_epochs && n_epochs != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "training history: one epoch label per value");
  return DATAMUNGE_OK;
}

/** @brief Epoch label @p i: epochs[i], or i + 1 without labels. */
static double tr_label(const double* epochs, size_t n_epochs, size_t i) {
  return n_epochs ? epochs[i] : (double)(i + 1);
}

datamunge_status datamunge_stats_best_epoch(const datamunge_stats_MetricHistory* m, const double* epochs,
                                            size_t n_epochs, datamunge_stats_BestEpoch* out) {
  const size_t n = m->n_validation;
  size_t best = n, i;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_epoch: no validation series");
  DATAMUNGE_TRY(tr_check_labels(n, n_epochs));
  for (i = 0; i < n; ++i) {
    const double v = m->validation[i];
    if (isnan(v)) continue;
    if (best == n || (m->higher_is_better ? v > m->validation[best] : v < m->validation[best])) best = i;
  }
  if (best == n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_epoch: every validation value is NaN");
  out->index = best, out->epoch = tr_label(epochs, n_epochs, best), out->value = m->validation[best];
  return DATAMUNGE_OK;
}

/** @brief Draws the panel of metric @p q. */
static datamunge_status tr_history_panel(datamunge_plot_PlotBuilder* p, const datamunge_stats_MetricHistory* m,
                                         int selected, const double* e, size_t n,
                                         const datamunge_stats_BestEpoch* sel) {
  static const char who[] = "plot_training_history";
  const double* series[2];
  size_t ns[2], s, i, nm = 0;
  double lo = 1e300, hi = -1e300, span, mx[2], my[2];
  datamunge_text_buffer t = {0};
  datamunge_status st = DATAMUNGE_OK;
  series[0] = m->train, ns[0] = m->n_train, series[1] = m->validation, ns[1] = m->n_validation;
  for (s = 0; s < 2; ++s)
    for (i = 0; i < ns[s]; ++i) {
      const double v = series[s][i];
      if (isfinite(v)) lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
  if (lo > hi) lo = 0, hi = 1;
  span = hi - lo > 0 ? hi - lo : 1.0;
  {
    const double lx[2] = {sel->epoch, sel->epoch}, ly[2] = {lo - 0.05 * span, hi + 0.05 * span};
    DATAMUNGE_TRY(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(""), tr_slate, 1.2));
  }
  if (m->n_train) DATAMUNGE_TRY(datamunge_plot_line(p, e, n, m->train, m->n_train, datamunge_text_of("training"), tr_blue, 2.0));
  if (m->n_validation)
    DATAMUNGE_TRY(datamunge_plot_line(p, e, n, m->validation, m->n_validation, datamunge_text_of("validation"), tr_red, 2.0));
  for (s = 0; s < 2; ++s)
    if (ns[s] && isfinite(series[s][sel->index])) mx[nm] = sel->epoch, my[nm] = series[s][sel->index], ++nm;
  if (nm) {
    datamunge_text_appendf(&t, "selected epoch ");
    tr_fv(&t, sel->epoch);
    if (t.failed) {
      datamunge_text_buffer_free(&t);
      return tr_oom(who);
    }
    st = datamunge_plot_points(p, mx, nm, my, nm, datamunge_text_n(t.data, t.size), tr_green, 6.0);
    datamunge_text_buffer_free(&t);
    if (st != DATAMUNGE_OK) return st;
  }
  datamunge_text_appendf(&t, "selected epoch ");
  tr_fv(&t, sel->epoch);
  datamunge_text_appendf(&t, ":");
  if (m->n_train) {
    datamunge_text_appendf(&t, " train ");
    tr_fv(&t, m->train[sel->index]);
  }
  if (m->n_validation) {
    datamunge_text_appendf(&t, "%s validation ", m->n_train ? "," : "");
    tr_fv(&t, m->validation[sel->index]);
    if (selected) {
      datamunge_text_appendf(&t, "; final validation ");
      tr_fv(&t, m->validation[m->n_validation - 1]);
    } else {
      datamunge_stats_BestEpoch b;
      if ((st = datamunge_stats_best_epoch(m, e, n, &b)) != DATAMUNGE_OK) goto done;
      datamunge_text_appendf(&t, "; best validation ");
      tr_fv(&t, b.value);
      datamunge_text_appendf(&t, " at epoch ");
      tr_fv(&t, b.epoch);
    }
  }
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * span, hi + 0.4 * span)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, m->name)) != DATAMUNGE_OK) goto done;
  if ((st = tr_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("epoch"))) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, m->name);
done:
  datamunge_text_buffer_free(&t);
  return st;
}

datamunge_status datamunge_stats_plot_training_history(datamunge_plot_PlotBuilder* const* panels,
                                                       const datamunge_stats_MetricHistory* metrics, size_t n_metrics,
                                                       const double* epochs, size_t n_epochs, size_t select_by) {
  static const char who[] = "plot_training_history";
  datamunge_stats_BestEpoch sel;
  double* e = NULL;
  size_t n = 0, q, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n_metrics == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_training_history: no metrics");
  if (select_by >= n_metrics)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_training_history: select_by out of range");
  for (q = 0; q < n_metrics; ++q) {
    const size_t sizes[2] = {metrics[q].n_train, metrics[q].n_validation};
    for (i = 0; i < 2; ++i)
      if (sizes[i]) {
        if (n && sizes[i] != n)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_training_history: series differ in length");
        n = sizes[i];
      }
  }
  DATAMUNGE_TRY(tr_check_labels(n, n_epochs));
  if (n > SIZE_MAX / sizeof(double)) return tr_oom(who);
  e = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!e) return tr_oom(who);
  for (i = 0; i < n; ++i) e[i] = tr_label(epochs, n_epochs, i);
  if ((st = datamunge_stats_best_epoch(&metrics[select_by], e, n, &sel)) != DATAMUNGE_OK) goto done;
  for (q = 0; q < n_metrics && st == DATAMUNGE_OK; ++q)
    st = tr_history_panel(panels[q], &metrics[q], q == select_by, e, n, &sel);
done:
  datamunge_free(e);
  return st;
}

datamunge_status datamunge_stats_plot_lr_schedules(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_stats_NamedSchedule* schedules, size_t ns) {
  static const char who[] = "plot_lr_schedules";
  const datamunge_plot_RGB* pal = NULL;
  const size_t npal = datamunge_plot_class_palette(&pal);
  datamunge_text_buffer sub = {0};
  double* t = NULL;
  double hi = 0;
  size_t n, q, i;
  datamunge_status st = DATAMUNGE_OK;
  if (ns == 0 || schedules[0].n_rates == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_lr_schedules: need nonempty schedules");
  n = schedules[0].n_rates;
  if (n > SIZE_MAX / sizeof(double)) return tr_oom(who);
  t = (double*)datamunge_alloc(n * sizeof(double));
  if (!t) return tr_oom(who);
  for (i = 0; i < n; ++i) t[i] = (double)i;
  datamunge_text_appendf(&sub, "summed rate over %zu updates:", n);
  for (q = 0; q < ns; ++q) {
    const datamunge_stats_NamedSchedule* s = &schedules[q];
    double sum = 0;
    if (s->n_rates != n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_lr_schedules: schedules differ in length");
      goto done;
    }
    for (i = 0; i < n; ++i) sum += s->rates[i], hi = hi < s->rates[i] ? s->rates[i] : hi;
    if ((st = datamunge_plot_line(p, t, n, s->rates, n, s->name, pal[q % npal], 2.0)) != DATAMUNGE_OK) goto done;
    datamunge_text_appendf(&sub, "%s ", q ? ";" : "");
    datamunge_text_append(&sub, s->name);
    datamunge_text_appendf(&sub, " ");
    {
      char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      datamunge_plot_format_value(sum, 4, buf, sizeof buf);
      datamunge_text_append(&sub, datamunge_text_of(buf));
    }
  }
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, 1.5 * (hi > 0 ? hi : 1.0))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Learning-rate schedules"))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = tr_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("update"))) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("learning rate"));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(t);
  return st;
}

datamunge_status datamunge_stats_lr_range_test(const double* lr, size_t n, const double* loss, size_t n_loss,
                                               double beta, double skip_start, double* smoothed,
                                               datamunge_stats_LrRangeTest* r) {
  static const char bad[] = "lr_range_test: rates must be positive and increasing, losses finite";
  double avg = 0, pw = 1, best = 1e300;
  size_t i, first, floor_index;
  if (n < 3 || n_loss != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lr_range_test: need at least three paired points");
  if (!(beta >= 0 && beta < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lr_range_test: beta must be in [0, 1)");
  if (!(skip_start >= 0 && skip_start < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lr_range_test: skip_start must be in [0, 1)");
  for (i = 0; i < n; ++i)
    if (!(lr[i] > 0) || !isfinite(loss[i]) || (i && !(lr[i] > lr[i - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", bad);
  for (i = 0; i < n; ++i) {
    avg = beta * avg + (1 - beta) * loss[i], pw *= beta;
    smoothed[i] = avg / (1 - pw);
  }
  r->minimum = 0;
  for (i = 1; i < n; ++i)
    if (smoothed[i] < smoothed[r->minimum]) r->minimum = i;
  floor_index = (size_t)floor(skip_start * (double)n);
  first = floor_index < r->minimum ? floor_index : r->minimum;
  r->steepest = first;
  for (i = first; i <= r->minimum; ++i) {
    const size_t a = i ? i - 1 : 0, b = i + 1 < n - 1 ? i + 1 : n - 1;
    const double slope = (smoothed[b] - smoothed[a]) / (log10(lr[b]) - log10(lr[a]));
    if (slope < best) best = slope, r->steepest = i;
  }
  r->steepest_lr = lr[r->steepest], r->minimum_lr = lr[r->minimum];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_lr_range_test(datamunge_plot_PlotBuilder* p, const double* lr, size_t n,
                                                    const double* loss, size_t n_loss, double beta,
                                                    double skip_start) {
  static const char who[] = "plot_lr_range_test";
  static const datamunge_plot_RGB raw_colour = {148, 163, 184, 0.7};
  datamunge_stats_LrRangeTest r;
  datamunge_plot_AxisTicks ticks = {NULL, NULL, 0};
  datamunge_text* labels = NULL;
  datamunge_text_buffer sub = {0};
  double *sm = NULL, *x, *raw, first, floor_v, cap, lo = 1e300;
  size_t i, clipped = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double) / 3) return tr_oom(who);
  sm = (double*)datamunge_alloc((n ? 3 * n : 1) * sizeof(double));
  if (!sm) return tr_oom(who);
  x = sm + n, raw = x + n;
  if ((st = datamunge_stats_lr_range_test(lr, n, loss, n_loss, beta, skip_start, sm, &r)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) x[i] = log10(lr[i]);
  if ((st = datamunge_plot_log10_ticks(lr[0], lr[n - 1], &ticks)) != DATAMUNGE_OK) goto done;
  /* Keep the view on the useful range: divergent losses would flatten everything else. */
  first = sm[0], floor_v = sm[r.minimum];
  cap = first + 1.5 * (first - floor_v + 1e-12);
  for (i = 0; i < n; ++i) {
    const double v = loss[i];
    clipped += v > cap, raw[i] = cap < v ? cap : v;
  }
  {
    /* The smoothed curve, clipped; the suggestions are read from it before. */
    const double steep_y = cap < sm[r.steepest] ? cap : sm[r.steepest];
    const double min_y = cap < sm[r.minimum] ? cap : sm[r.minimum];
    const double sx = x[r.steepest], mx = x[r.minimum], sm_min = sm[r.minimum];
    for (i = 0; i < n; ++i) sm[i] = cap < sm[i] ? cap : sm[i];
    if ((st = datamunge_plot_line(p, x, n, raw, n, datamunge_text_of("loss"), raw_colour, 1.0)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_line(p, x, n, sm, n, datamunge_text_of("smoothed loss"), tr_blue, 2.2)) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_plot_points(p, &sx, 1, &steep_y, 1, datamunge_text_of("steepest descent"), tr_green, 7.0)) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_plot_points(p, &mx, 1, &min_y, 1, datamunge_text_of("minimum"), tr_red, 7.0)) != DATAMUNGE_OK)
      goto done;
    for (i = 0; i < n; ++i) lo = raw[i] < lo ? raw[i] : lo;
    if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (cap - lo),
                                                       cap + 0.35 * (cap - lo))) != DATAMUNGE_OK)
      goto done;
    labels = (datamunge_text*)datamunge_alloc((ticks.n ? ticks.n : 1) * sizeof(*labels));
    if (!labels) {
      st = tr_oom(who);
      goto done;
    }
    for (i = 0; i < ticks.n; ++i) labels[i] = datamunge_text_of(ticks.labels[i]);
    if ((st = datamunge_plot_x_ticks(p, ticks.positions, ticks.n, labels, ticks.n)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Learning-rate range test"))) !=
        DATAMUNGE_OK)
      goto done;
    datamunge_text_appendf(&sub, "steepest descent at lr %.3g; minimum smoothed loss ", r.steepest_lr);
    tr_fv(&sub, sm_min);
    datamunge_text_appendf(&sub, " at lr %.3g", r.minimum_lr);
  }
  if (clipped) {
    char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(cap, 3, buf, sizeof buf);
    datamunge_text_appendf(&sub, "; %zu losses above %s drawn at the top", clipped, buf);
  }
  if ((st = tr_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("learning rate (log scale)"))) !=
      DATAMUNGE_OK)
    goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("loss"));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&ticks);
  datamunge_free(sm);
  return st;
}
