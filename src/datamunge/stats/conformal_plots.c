/** @file conformal_plots.c
 *  @brief Conformal interval and prediction-set diagnostics (C port of conformal_plots.cpp).
 */
#include <datamunge/stats/conformal_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kRed = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};
static const datamunge_plot_RGB kMethods[6] = {{37, 99, 235, 1.0},  {220, 38, 38, 1.0},  {22, 163, 74, 1.0},
                                               {217, 119, 6, 1.0},  {124, 58, 237, 1.0}, {8, 145, 178, 1.0}};

static datamunge_status no_memory(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

static datamunge_status set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text_buffer* b,
                                   const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return no_memory(who);
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** Stable merge sort of indices by x. */
static void sort_by_x(size_t* a, size_t* tmp, size_t n, const double* x) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) tmp[k++] = x[a[r]] < x[a[l]] ? a[r++] : a[l++];
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_plot_conformal_intervals(datamunge_plot_PlotBuilder* band,
                                                         datamunge_plot_PlotBuilder* cond, const double* x, size_t n,
                                                         const double* truth, size_t n_truth, const double* lower,
                                                         size_t n_lower, const double* upper, size_t n_upper,
                                                         const datamunge_stats_ConformalIntervalPlotOptions* o) {
  static const char who[] = "plot_conformal_intervals";
  static const datamunge_plot_RGB band_color = {191, 219, 254, 0.8}, covered = {100, 116, 139, 0.7};
  const datamunge_text empty = {"", 0};
  char* hit = NULL;
  size_t *order = NULL, *tmp = NULL;
  double *buf = NULL, *bx, *by, *cx, *cy, *mx, *my, *hb = NULL, *cb, *mid, *rate, *el, *eu;
  datamunge_text_buffer t = {0};
  double cover = 0, width = 0, nd, lo, hi, step, rmin = 1, rmax = 0, ylo;
  size_t i, shown, nc = 0, nm = 0, b, nmid = 0;
  datamunge_status st;
  if (n == 0 || n_truth != n || n_lower != n || n_upper != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_intervals: inputs must be non-empty and of equal length");
  if (!(o->alpha > 0 && o->alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_intervals: alpha must lie in (0, 1)");
  if (o->bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_intervals: need at least one bin");
  hit = (char*)datamunge_alloc(n);
  if (!hit) return no_memory(who);
  for (i = 0; i < n; ++i) {
    if (!isfinite(x[i]) || !isfinite(truth[i]) || !isfinite(lower[i]) || !isfinite(upper[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_intervals: values must be finite");
      goto done;
    }
    if (lower[i] > upper[i]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_intervals: lower limit above upper limit");
      goto done;
    }
    hit[i] = truth[i] >= lower[i] && truth[i] <= upper[i];
    cover += hit[i], width += upper[i] - lower[i];
  }
  nd = (double)n;
  cover /= nd, width /= nd;
  /* Band panel. */
  shown = o->max_points < n ? o->max_points : n;
  order = (size_t*)datamunge_alloc((shown ? shown : 1) * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc((shown ? shown : 1) * sizeof(size_t));
  buf = (double*)datamunge_alloc((6 * shown + 1) * sizeof(double));
  if (!order || !tmp || !buf) {
    st = no_memory(who);
    goto done;
  }
  /* bx, by: 2 * shown each; cx, cy, mx, my share the last 2 * shown slots. */
  bx = buf, by = buf + 2 * shown;
  for (i = 0; i < shown; ++i) order[i] = i;
  sort_by_x(order, tmp, shown, x);
  for (i = 0; i < shown; ++i) bx[i] = x[order[i]], by[i] = lower[order[i]];
  for (i = 0; i < shown; ++i) bx[shown + i] = x[order[shown - 1 - i]], by[shown + i] = upper[order[shown - 1 - i]];
  for (i = 0; i < shown; ++i) {
    if (hit[i])
      ++nc;
    else
      ++nm;
  }
  {
    double* pts = buf + 4 * shown;
    size_t a = 0, z = 0;
    cx = pts, cy = pts + nc, mx = pts + 2 * nc, my = pts + 2 * nc + nm;
    for (i = 0; i < shown; ++i) {
      if (hit[i])
        cx[a] = x[i], cy[a] = truth[i], ++a;
      else
        mx[z] = x[i], my[z] = truth[i], ++z;
    }
  }
  TRY_GOTO(datamunge_plot_polygon(band, bx, 2 * shown, by, 2 * shown, band_color, true));
  if (nc) TRY_GOTO(datamunge_plot_points(band, cx, nc, cy, nc, datamunge_text_of("covered"), covered, 3));
  if (nm) TRY_GOTO(datamunge_plot_points(band, mx, nm, my, nm, datamunge_text_of("outside"), kRed, 3.5));
  TRY_GOTO(datamunge_plot_set_text(band, DATAMUNGE_PLOT_TITLE, o->title));
  datamunge_text_appendf(&t, "coverage %.1f%% (target %g%%); mean width %.3g", 100 * cover, 100 * (1 - o->alpha), width);
  TRY_GOTO(set_buffer(band, DATAMUNGE_PLOT_SUBTITLE, &t, who));
  TRY_GOTO(datamunge_plot_set_text(band, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  TRY_GOTO(datamunge_plot_set_text(band, DATAMUNGE_PLOT_Y_LABEL, o->y_label));
  /* Conditional coverage. */
  lo = x[0], hi = x[0];
  for (i = 1; i < n; ++i) {
    if (x[i] < lo) lo = x[i];
    if (hi < x[i]) hi = x[i];
  }
  step = hi > lo ? (hi - lo) / (double)o->bins : 1.0;
  hb = (double*)datamunge_alloc(6 * o->bins * sizeof(double));
  if (!hb) {
    st = no_memory(who);
    goto done;
  }
  cb = hb + o->bins, mid = hb + 2 * o->bins, rate = hb + 3 * o->bins, el = hb + 4 * o->bins, eu = hb + 5 * o->bins;
  for (b = 0; b < o->bins; ++b) hb[b] = 0.0, cb[b] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t k = (size_t)((x[i] - lo) / step);
    const size_t bb = o->bins - 1 < k ? o->bins - 1 : k;
    hb[bb] += hit[i], cb[bb] += 1;
  }
  for (b = 0; b < o->bins; ++b) {
    double r, v, se, a, e;
    if (cb[b] == 0) continue;
    r = hb[b] / cb[b];
    v = r * (1 - r);
    se = sqrt((v < 1e-12 ? 1e-12 : v) / cb[b]);
    mid[nmid] = lo + step * ((double)b + 0.5), rate[nmid] = r;
    a = r - 2 * se, e = r + 2 * se;
    el[nmid] = 0.0 < a ? a : 0.0, eu[nmid] = e < 1.0 ? e : 1.0;
    rmin = r < rmin ? r : rmin, rmax = rmax < r ? r : rmax;
    ++nmid;
  }
  TRY_GOTO(datamunge_plot_abline(cond, 1 - o->alpha, 0.0, kRed, 1.2));
  TRY_GOTO(datamunge_plot_segments(cond, mid, nmid, el, nmid, mid, nmid, eu, nmid, kBlue, 2.0));
  TRY_GOTO(datamunge_plot_line(cond, mid, nmid, rate, nmid, empty, kBlue, 1.6));
  TRY_GOTO(datamunge_plot_points(cond, mid, nmid, rate, nmid, empty, kBlue, 6));
  ylo = 1 - o->alpha;
  for (i = 0; i < nmid; ++i) ylo = el[i] < ylo ? el[i] : ylo;
  TRY_GOTO(datamunge_plot_set_text(cond, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Coverage by bin")));
  datamunge_text_appendf(&t, "%zu bins: %.1f%% to %.1f%%; bars \xc2\xb1" "2 SE; red: target", nmid, 100 * rmin,
                         100 * rmax);
  TRY_GOTO(set_buffer(cond, DATAMUNGE_PLOT_SUBTITLE, &t, who));
  TRY_GOTO(datamunge_plot_set_text(cond, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  TRY_GOTO(datamunge_plot_set_text(cond, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Coverage")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(cond), lo, hi > lo ? hi : lo + 1));
  {
    const double y0 = ylo - 0.05;
    TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(cond), 0.0 < y0 ? y0 : 0.0, 1.02));
  }
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(hit);
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(buf);
  datamunge_free(hb);
  return st;
}

datamunge_status datamunge_stats_plot_conformal_sets(datamunge_plot_PlotBuilder* sizes,
                                                    datamunge_plot_PlotBuilder* cc,
                                                    const datamunge_stats_ConformalEvaluationView* ev, size_t m,
                                                    const datamunge_text* methods, size_t n_methods,
                                                    const datamunge_text* classes, size_t k, double alpha) {
  static const char who[] = "plot_conformal_sets";
  const double nan_value = NAN;
  double *sp = NULL, w, top = 0, cmin = 1, cmax = 0, lowest = 1 - alpha, base;
  char* labels = NULL;
  datamunge_text* sl = NULL;
  datamunge_text_buffer t = {0};
  size_t j, s, c;
  datamunge_status st;
  if (m == 0 || n_methods != m || k == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_sets: need one name per evaluation and classes");
  if (!(alpha > 0 && alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_sets: alpha must lie in (0, 1)");
  for (j = 0; j < m; ++j)
    if (ev[j].n_class_coverage != k || ev[j].n_size_counts == 0 || ev[j].n_size_counts > k + 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_conformal_sets: evaluation does not match the classes");
  w = 0.8 / (double)m;
  /* Set sizes. */
  sp = (double*)datamunge_alloc((k + 1) * sizeof(double));
  sl = (datamunge_text*)datamunge_alloc((k + 1) * sizeof(datamunge_text));
  labels = (char*)datamunge_alloc((k + 1) * 24);
  if (!sp || !sl || !labels) {
    st = no_memory(who);
    goto done;
  }
  for (s = 0; s <= k; ++s) {
    const int len = datamunge_text_snprintf(labels + 24 * s, 24, "%zu", s);
    sp[s] = (double)s, sl[s] = datamunge_text_n(labels + 24 * s, (size_t)len);
  }
  for (j = 0; j < m; ++j) {
    size_t sum = 0;
    double total;
    for (s = 0; s < ev[j].n_size_counts; ++s) sum += ev[j].size_counts[s];
    total = (double)sum;
    for (s = 0; s < ev[j].n_size_counts; ++s) {
      const double f = total > 0 ? (double)ev[j].size_counts[s] / total : 0.0;
      const double x0 = (double)s - 0.4 + w * (double)j;
      if (f > 0) {
        const double px[4] = {x0, x0 + 0.92 * w, x0 + 0.92 * w, x0}, py[4] = {0, 0, f, f};
        TRY_GOTO(datamunge_plot_polygon(sizes, px, 4, py, 4, kMethods[j % 6], true));
      }
      top = top < f ? f : top;
    }
    datamunge_text_append(&t, methods[j]);
    datamunge_text_appendf(&t, " (mean size %.2f)", ev[j].average_set_size);
    if (t.failed) {
      st = no_memory(who);
      goto done;
    }
    TRY_GOTO(datamunge_plot_line(sizes, &nan_value, 1, &nan_value, 1, datamunge_text_n(t.data, t.size), kMethods[j % 6], 6));
    datamunge_text_buffer_free(&t);
  }
  TRY_GOTO(datamunge_plot_x_ticks(sizes, sp, k + 1, sl, k + 1));
  datamunge_text_append(&t, datamunge_text_of("empty sets: "));
  for (j = 0; j < m; ++j) {
    if (j) datamunge_text_append(&t, datamunge_text_of(", "));
    datamunge_text_append(&t, methods[j]);
    datamunge_text_appendf(&t, " %.1f%%", 100 * ev[j].empty_rate);
  }
  TRY_GOTO(datamunge_plot_set_text(sizes, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Prediction-set sizes")));
  TRY_GOTO(set_buffer(sizes, DATAMUNGE_PLOT_SUBTITLE, &t, who));
  TRY_GOTO(datamunge_plot_set_text(sizes, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Classes in the set")));
  TRY_GOTO(datamunge_plot_set_text(sizes, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Share of test points")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(sizes), -0.6, (double)k + 0.6));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(sizes), 0, (top < 1.0 ? top : 1.0) * 1.35));
  /* Class-conditional coverage. */
  for (c = 0; c < k; ++c)
    for (j = 0; j < m; ++j) {
      const double v = ev[j].class_coverage[c];
      if (isfinite(v)) {
        cmin = v < cmin ? v : cmin;
        cmax = cmax < v ? v : cmax;
        lowest = v < lowest ? v : lowest;
      }
    }
  /* The axis starts below the lowest coverage, so bars rise from there rather than from 0. */
  {
    const double b0 = lowest - 0.15;
    base = 0.0 < b0 ? b0 : 0.0;
  }
  for (c = 0; c < k; ++c) {
    for (j = 0; j < m; ++j) {
      const double v = ev[j].class_coverage[c];
      double x0;
      if (!isfinite(v)) continue;
      x0 = (double)c - 0.4 + w * (double)j;
      {
        const double px[4] = {x0, x0 + 0.92 * w, x0 + 0.92 * w, x0}, py[4] = {base, base, v, v};
        TRY_GOTO(datamunge_plot_polygon(cc, px, 4, py, 4, kMethods[j % 6], true));
      }
    }
  }
  for (j = 0; j < m; ++j) {
    datamunge_text_append(&t, methods[j]);
    datamunge_text_appendf(&t, " (overall %.1f%%)", 100 * ev[j].coverage);
    if (t.failed) {
      st = no_memory(who);
      goto done;
    }
    TRY_GOTO(datamunge_plot_line(cc, &nan_value, 1, &nan_value, 1, datamunge_text_n(t.data, t.size), kMethods[j % 6], 6));
    datamunge_text_buffer_free(&t);
  }
  TRY_GOTO(datamunge_plot_abline(cc, 1 - alpha, 0.0, kInk, 1.4));
  TRY_GOTO(datamunge_plot_x_ticks(cc, sp, k, classes, k));
  TRY_GOTO(datamunge_plot_set_text(cc, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Coverage by true class")));
  datamunge_text_appendf(&t, "class coverage from %.1f%% to %.1f%%; target %g%%", 100 * cmin, 100 * cmax,
                         100 * (1 - alpha));
  TRY_GOTO(set_buffer(cc, DATAMUNGE_PLOT_SUBTITLE, &t, who));
  TRY_GOTO(datamunge_plot_set_text(cc, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("")));
  TRY_GOTO(datamunge_plot_set_text(cc, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Coverage")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(cc), -0.6, (double)k - 0.4));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(cc), base, 1.12));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(sp);
  datamunge_free(sl);
  datamunge_free(labels);
  return st;
}
