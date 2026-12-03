/** @file meta_plots.c
 *  @brief Forest, funnel, Baujat, Galbraith, L'Abbe, leave-one-out and cumulative
 *         meta-analysis plots (C port of the C++ meta_plots.cpp). */

#include <datamunge/stats/meta_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/random/distributions.h>

#include "detail/model_plot_helpers.h"

#include <math.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

#define NONE datamunge_text_n(NULL, 0)

static const datamunge_plot_RGB kBlue = DATAMUNGE_STATS_PLOT_BLUE, kRed = DATAMUNGE_STATS_PLOT_RED,
                                kGrey = DATAMUNGE_STATS_PLOT_GREY, kLight = DATAMUNGE_STATS_PLOT_LIGHT,
                                kInk = DATAMUNGE_STATS_PLOT_INK;

static datamunge_plot_RGB rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

static datamunge_status nomem(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/* ------------------------------------------------------------------ string list */

/* Strings appended one after another into one buffer. */
typedef struct strings {
  datamunge_text_buffer b;
  size_t* start;
  size_t* len;
  size_t n;
} strings;

static bool strings_init(strings* s, size_t cap) {
  s->b.data = NULL, s->b.size = 0, s->b.capacity = 0, s->b.failed = 0;
  s->n = 0;
  s->start = (size_t*)datamunge_alloc((cap ? 2 * cap : 1) * sizeof *s->start);
  s->len = s->start + cap;
  return s->start != NULL;
}
static void strings_free(strings* s) {
  datamunge_text_buffer_free(&s->b);
  datamunge_free(s->start);
}
static void strings_open(strings* s) { s->start[s->n] = s->b.size; }
static void strings_close(strings* s) {
  s->len[s->n] = s->b.size - s->start[s->n];
  ++s->n;
}
static datamunge_text strings_at(const strings* s, size_t i) {
  return datamunge_text_n(s->b.data ? s->b.data + s->start[i] : NULL, s->len[i]);
}
/* Text views of all strings (valid while @p s is unchanged); NULL on allocation failure. */
static datamunge_text* strings_views(const strings* s, bool reversed) {
  datamunge_text* v = (datamunge_text*)datamunge_alloc((s->n ? s->n : 1) * sizeof *v);
  size_t i;
  if (!v) return NULL;
  for (i = 0; i < s->n; ++i) v[i] = strings_at(s, reversed ? s->n - 1 - i : i);
  return v;
}

/* Appends labels[i], or prefix + (i + 1) without labels (C++ label_of()). */
static void append_label(datamunge_text_buffer* b, const datamunge_text* labels, size_t n_labels, size_t i,
                         const char* prefix) {
  if (n_labels == 0) datamunge_text_appendf(b, "%s%zu", prefix, i + 1);
  else datamunge_text_append(b, labels[i]);
}

/* ------------------------------------------------------------------ shared checks */

static datamunge_status check_studies(const double* y, size_t ny, const double* v, size_t nv, size_t min,
                                      const char* who) {
  size_t i;
  if (ny != nv) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one variance per effect", who);
  if (ny < min) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least %zu studies", who, min);
  for (i = 0; i < ny; ++i)
    if (!isfinite(y[i]) || !(v[i] > 0) || !isfinite(v[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: effects must be finite and variances positive", who);
  return DATAMUNGE_OK;
}

static datamunge_status check_labels(size_t n_labels, size_t k, const char* who) {
  if (n_labels != 0 && n_labels != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one label per study", who);
  return DATAMUNGE_OK;
}

static void ratio_text(char* out, size_t size, double r) {
  if (r >= 1) datamunge_text_snprintf(out, size, "%g", r);
  else datamunge_text_snprintf(out, size, "%.2g", r);
}

/* Ratio tick positions (log scale) within [lo, hi] on the x axis. */
static datamunge_status ratio_ticks(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  static const double first[13] = {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0};
  static const double second[5] = {0.25, 0.75, 1.5, 3.0, 4.0};
  double pos[18], sp[18];
  char lab[18][32];
  datamunge_text sl[18];
  size_t idx[18], n = 0, i, j;
  for (i = 0; i < 13; ++i)
    if (log(first[i]) >= lo && log(first[i]) <= hi) pos[n] = log(first[i]), ratio_text(lab[n], sizeof lab[n], first[i]), ++n;
  if (n < 3)
    for (i = 0; i < 5; ++i)
      if (log(second[i]) >= lo && log(second[i]) <= hi)
        pos[n] = log(second[i]), ratio_text(lab[n], sizeof lab[n], second[i]), ++n;
  /* Positions are distinct: any sort gives the C++ order. */
  for (i = 0; i < n; ++i) idx[i] = i;
  for (i = 1; i < n; ++i) {
    const size_t x = idx[i];
    for (j = i; j > 0 && pos[x] < pos[idx[j - 1]]; --j) idx[j] = idx[j - 1];
    idx[j] = x;
  }
  for (i = 0; i < n; ++i) sp[i] = pos[idx[i]], sl[i] = datamunge_text_of(lab[idx[i]]);
  return datamunge_plot_x_ticks(p, sp, n, sl, n);
}

static double max_of(const double* v, size_t n) { /* std::max_element: the first largest */
  double m = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (m < v[i]) m = v[i];
  return m;
}
static double min_of(const double* v, size_t n) { /* std::min_element: the first smallest */
  double m = v[0];
  size_t i;
  for (i = 1; i < n; ++i)
    if (v[i] < m) m = v[i];
  return m;
}

static datamunge_status left_margin(datamunge_plot_PlotBuilder* p, const datamunge_text* lab, size_t n) {
  size_t longest = 0, i;
  double left;
  for (i = 0; i < n; ++i) longest = longest < lab[i].size ? lab[i].size : longest;
  left = 6.5 * (double)longest + 30.0;
  return datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), 110.0 < left ? left : 110.0, 24, 72, 72);
}

/* ------------------------------------------------------------------ forest */

datamunge_status datamunge_stats_plot_forest(datamunge_plot_PlotBuilder* p, const double* effects, size_t n_effects,
                                            const double* variances, size_t n_variances,
                                            const datamunge_stats_MetaAnalysis* fit, const datamunge_text* labels,
                                            size_t n_labels, bool ratio_scale, datamunge_text x_label,
                                            double confidence) {
  static const char* who = "plot_forest";
  const size_t k = n_effects;
  strings names;
  double *ticks = NULL, *pos = NULL, z, wmax, lo, hi, top, bottom, pad;
  datamunge_text* lab = NULL;
  datamunge_text_buffer sub = {0};
  char* subtitle = NULL;
  size_t i, nt = 0;
  bool pi;
  datamunge_status st;
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 1, who));
  if (fit->k != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_forest: the fit is for a different number of studies");
  if (n_labels != 0 && n_labels != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_forest: one label per study");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_forest: confidence must lie in (0, 1)");
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z));
  wmax = max_of(fit->weights, k);
  pi = fit->tau2 > 0;
  if (!strings_init(&names, k + 2)) return nomem(who);
  ticks = (double*)datamunge_alloc(2 * (k + 2) * sizeof *ticks);
  if (!ticks) {
    st = nomem(who);
    goto done;
  }
  pos = ticks + k + 2;
  {
    const double pl = pi ? fit->prediction_lower : fit->lower, pu = pi ? fit->prediction_upper : fit->upper;
    lo = pl < fit->lower ? pl : fit->lower;
    hi = fit->upper < pu ? pu : fit->upper;
  }
  top = (double)k;
  for (i = 0; i < k; ++i) {
    const double y = top - (double)i, se = sqrt(variances[i]);
    const double a = effects[i] - z * se, b = effects[i] + z * se;
    lo = a < lo ? a : lo, hi = hi < b ? b : hi;
    CHECK(datamunge_plot_segments(p, &a, 1, &y, 1, &b, 1, &y, 1, kInk, 1.3));
    CHECK(datamunge_plot_points(p, &effects[i], 1, &y, 1, NONE, kBlue, 2.5 + 7.5 * sqrt(fit->weights[i] / wmax)));
    ticks[nt++] = y;
    strings_open(&names);
    append_label(&names.b, labels, n_labels, i, "Study ");
    datamunge_text_appendf(&names.b, " (%.1f%%)", 100 * fit->weights[i]);
    strings_close(&names);
  }
  {
    const double yd = -0.2, h = 0.38;
    const double px[4] = {fit->lower, fit->estimate, fit->upper, fit->estimate}, py[4] = {yd, yd + h, yd, yd - h};
    CHECK(datamunge_plot_polygon(p, px, 4, py, 4, kRed, true));
    ticks[nt++] = yd;
    strings_open(&names);
    datamunge_text_append(&names.b, datamunge_text_of(fit->tau2 > 0 || !isnan(fit->tau2_lower) ? "Random effects"
                                                                                               : "Common effect"));
    strings_close(&names);
    bottom = yd - 0.8;
    if (pi) {
      const double yp = yd - 0.9;
      const double xs[2] = {fit->prediction_lower, fit->prediction_upper}, y0[2] = {yp - 0.15, yp - 0.15},
                   y1[2] = {yp + 0.15, yp + 0.15};
      CHECK(datamunge_plot_segments(p, &xs[0], 1, &yp, 1, &xs[1], 1, &yp, 1, kRed, 2.2));
      CHECK(datamunge_plot_segments(p, xs, 2, y0, 2, xs, 2, y1, 2, kRed, 2.2));
      ticks[nt++] = yp;
      strings_open(&names);
      datamunge_text_append(&names.b, datamunge_text_of("Prediction interval"));
      strings_close(&names);
      bottom = yp - 0.7;
    }
  }
  if (names.b.failed) {
    st = nomem(who);
    goto done;
  }
  {
    const double zero = 0, y1 = top + 0.7;
    CHECK(datamunge_plot_segments(p, &zero, 1, &bottom, 1, &zero, 1, &y1, 1, kGrey, 1.0));
    CHECK(datamunge_plot_segments(p, &fit->estimate, 1, &bottom, 1, &fit->estimate, 1, &y1, 1,
                                  rgb(220, 38, 38, 0.35), 1.0));
  }
  for (i = 0; i < nt; ++i) pos[i] = ticks[nt - 1 - i];
  lab = strings_views(&names, true);
  if (!lab) {
    st = nomem(who);
    goto done;
  }
  CHECK(datamunge_plot_y_ticks(p, pos, nt, lab, nt));
  CHECK(left_margin(p, lab, nt));
  datamunge_text_appendf(&sub, "pooled %.3g [%.3g, %.3g]", ratio_scale ? exp(fit->estimate) : fit->estimate,
                         ratio_scale ? exp(fit->lower) : fit->lower, ratio_scale ? exp(fit->upper) : fit->upper);
  if (pi) datamunge_text_appendf(&sub, "; \xcf\x84\xc2\xb2 = %.3g, I\xc2\xb2 = %.0f%%", fit->tau2, fit->i2);
  CHECK(datamunge_text_take(&sub, &subtitle));
  pad = 0.05 * (hi - lo);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Forest plot")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL,
                                x_label.size ? x_label : datamunge_text_of(ratio_scale ? "Ratio (log scale)" : "Effect")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, NONE));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - pad, hi + pad));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), bottom, top + 0.7));
  if (ratio_scale) CHECK(ratio_ticks(p, lo - pad, hi + pad));
  st = DATAMUNGE_OK;
done:
  strings_free(&names);
  datamunge_free(ticks);
  datamunge_free(lab);
  datamunge_text_buffer_free(&sub);
  datamunge_free(subtitle);
  return st;
}

/* ------------------------------------------------------------------ funnel */

datamunge_status datamunge_stats_plot_funnel(datamunge_plot_PlotBuilder* p, const double* effects, size_t n_effects,
                                            const double* variances, size_t n_variances, double estimate,
                                            bool ratio_scale) {
  static const char* who = "plot_funnel";
  const double z10 = 1.6448536269514722, z05 = 1.959963984540054, z01 = 2.5758293035489004;
  const datamunge_plot_RGB c10 = rgb(203, 213, 225, 1.0), c05 = rgb(148, 163, 184, 1.0), c01 = rgb(100, 116, 139, 1.0);
  double smax = 0, lo, hi, pad, step, nice, t, *se = NULL, *pos = NULL;
  char (*lab)[32] = NULL;
  datamunge_text* labels = NULL;
  size_t i, n = n_effects, nt = 0, cap = 0;
  int s;
  datamunge_status st;
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 1, who));
  for (i = 0; i < n; ++i) {
    const double r = sqrt(variances[i]);
    smax = smax < r ? r : smax;
  }
  smax *= 1.08;
  {
    const double a = estimate - z05 * smax, b = -z01 * smax, c = estimate + z05 * smax, d = z01 * smax;
    lo = b < a ? b : a;
    hi = c < d ? d : c;
  }
  for (i = 0; i < n; ++i) lo = effects[i] < lo ? effects[i] : lo, hi = hi < effects[i] ? effects[i] : hi;
  pad = 0.04 * (hi - lo);
  lo -= pad, hi += pad;
  for (s = -1; s <= 1; s += 2) {
    const double edge = s > 0 ? hi : lo;
    const double x1[3] = {0, s * z10 * smax, s * z05 * smax}, x2[3] = {0, s * z05 * smax, s * z01 * smax},
                 y3[3] = {0, -smax, -smax};
    const double x4[4] = {0, s * z01 * smax, edge, edge}, y4[4] = {0, -smax, -smax, 0};
    CHECK(datamunge_plot_polygon(p, x1, 3, y3, 3, c10, true));
    CHECK(datamunge_plot_polygon(p, x2, 3, y3, 3, c05, true));
    CHECK(datamunge_plot_polygon(p, x4, 4, y4, 4, c01, true));
  }
  {
    const double lx[3] = {estimate - z05 * smax, estimate, estimate + z05 * smax}, ly[3] = {-smax, 0, -smax};
    const double ms = -smax, zero = 0;
    CHECK(datamunge_plot_line(p, lx, 3, ly, 3, NONE, kRed, 1.4));
    CHECK(datamunge_plot_segments(p, &estimate, 1, &ms, 1, &estimate, 1, &zero, 1, kRed, 1.4));
  }
  se = (double*)datamunge_alloc(n * sizeof *se);
  if (!se) {
    st = nomem(who);
    goto done;
  }
  for (i = 0; i < n; ++i) se[i] = -sqrt(variances[i]);
  CHECK(datamunge_plot_points(p, effects, n, se, n, NONE, rgb(17, 24, 39, 0.85), 4.5));
  /* Standard-error ticks, increasing downwards. */
  step = pow(10.0, floor(log10(smax / 4)));
  nice = smax / step > 20 ? 5 * step : smax / step > 8 ? 2 * step : step;
  for (t = 0; t <= smax + 1e-12; t += nice) {
    if (nt == cap) {
      const size_t nc = cap ? 2 * cap : 16;
      double* gp = (double*)datamunge_realloc(pos, nc * sizeof *pos);
      char(*gl)[32];
      if (!gp) {
        st = nomem(who);
        goto done;
      }
      pos = gp;
      gl = (char(*)[32])datamunge_realloc(lab, nc * sizeof *lab);
      if (!gl) {
        st = nomem(who);
        goto done;
      }
      lab = gl, cap = nc;
    }
    pos[nt] = -t;
    datamunge_text_snprintf(lab[nt], sizeof lab[nt], "%g", t);
    ++nt;
  }
  labels = (datamunge_text*)datamunge_alloc((nt ? nt : 1) * sizeof *labels);
  if (!labels) {
    st = nomem(who);
    goto done;
  }
  for (i = 0; i < nt; ++i) labels[i] = datamunge_text_of(lab[i]);
  CHECK(datamunge_plot_y_ticks(p, pos, nt, labels, nt));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Contour-enhanced funnel plot")));
  CHECK(datamunge_plot_set_text(
      p, DATAMUNGE_PLOT_SUBTITLE,
      datamunge_text_of("shading: p < 0.10, < 0.05, < 0.01 against 0; red: pooled \xc2\xb1 1.96 SE")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(ratio_scale ? "Ratio (log scale)" : "Effect")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Standard error")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo, hi));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -smax, 0.04 * smax));
  if (ratio_scale) CHECK(ratio_ticks(p, lo, hi));
  st = DATAMUNGE_OK;
done:
  datamunge_free(se);
  datamunge_free(pos);
  datamunge_free(lab);
  datamunge_free(labels);
  return st;
}

/* ------------------------------------------------------------------ Baujat, Galbraith */

datamunge_status datamunge_stats_plot_baujat(datamunge_plot_PlotBuilder* p, const double* effects, size_t n_effects,
                                            const double* variances, size_t n_variances, const datamunge_text* labels,
                                            size_t n_labels) {
  static const char* who = "plot_baujat";
  const size_t k = n_effects;
  double sw = 0, swy = 0, theta, *x, *y, xr, yr, q = 0;
  datamunge_text_buffer name = {0};
  size_t i;
  datamunge_status st;
  char sub[192];
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 3, who));
  DATAMUNGE_TRY(check_labels(n_labels, k, who));
  for (i = 0; i < k; ++i) sw += 1 / variances[i], swy += effects[i] / variances[i];
  theta = swy / sw;
  x = (double*)datamunge_alloc(2 * k * sizeof *x);
  if (!x) return nomem(who);
  y = x + k;
  for (i = 0; i < k; ++i) {
    const double w = 1 / variances[i];
    const double t_i = (swy - w * effects[i]) / (sw - w), var_i = 1 / (sw - w);
    x[i] = w * (effects[i] - theta) * (effects[i] - theta);
    y[i] = (theta - t_i) * (theta - t_i) / var_i;
  }
  CHECK(datamunge_plot_points(p, x, k, y, k, NONE, kBlue, 5));
  xr = max_of(x, k), yr = max_of(y, k);
  /* Label only the studies that stand out on either axis. */
  for (i = 0; i < k; ++i)
    if (x[i] > 0.15 * xr || y[i] > 0.15 * yr) {
      name.size = 0;
      append_label(&name, labels, n_labels, i, "");
      if (name.failed) {
        st = nomem(who);
        goto done;
      }
      CHECK(datamunge_plot_text(p, x[i], y[i] + 0.05 * yr, datamunge_text_n(name.data, name.size), kInk, 10, 0.5));
    }
  for (i = 0; i < k; ++i) q += x[i];
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Baujat plot")));
  datamunge_text_snprintf(sub, sizeof sub,
                          "common-effect fit; Q = %.3g on %zu df; labelled: above 15%% of either maximum", q, k - 1);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Contribution to Cochran's Q")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Influence on the pooled effect")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.04 * xr, xr * 1.1));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.04 * yr, yr * 1.15));
  st = DATAMUNGE_OK;
done:
  datamunge_free(x);
  datamunge_text_buffer_free(&name);
  return st;
}

/* libstdc++ std::clamp(v, lo, hi) = min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_stats_plot_galbraith(datamunge_plot_PlotBuilder* p, const double* effects,
                                               size_t n_effects, const double* variances, size_t n_variances,
                                               const datamunge_text* labels, size_t n_labels) {
  static const char* who = "plot_galbraith";
  const size_t k = n_effects;
  double sw = 0, swy = 0, theta, *buf, *x, *y, *ix, *iy, *ox, *oy, xm, ylo, yhi;
  size_t i, outside = 0, ni = 0, no = 0;
  datamunge_status st;
  char text[96];
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 2, who));
  DATAMUNGE_TRY(check_labels(n_labels, k, who));
  for (i = 0; i < k; ++i) sw += 1 / variances[i], swy += effects[i] / variances[i];
  theta = swy / sw;
  buf = (double*)datamunge_alloc(6 * k * sizeof *buf);
  if (!buf) return nomem(who);
  x = buf, y = x + k, ix = y + k, iy = ix + k, ox = iy + k, oy = ox + k;
  for (i = 0; i < k; ++i) x[i] = 1 / sqrt(variances[i]), y[i] = effects[i] / sqrt(variances[i]);
  xm = max_of(x, k) * 1.08;
  {
    const double px[4] = {0, xm, xm, 0}, py[4] = {-2, theta * xm - 2, theta * xm + 2, 2};
    const double lx[2] = {0, xm}, ly[2] = {0, theta * xm};
    CHECK(datamunge_plot_polygon(p, px, 4, py, 4, rgb(37, 99, 235, 0.12), true));
    datamunge_text_snprintf(text, sizeof text, "common effect %.3g", theta);
    CHECK(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(text), kBlue, 2.0));
    CHECK(datamunge_plot_abline(p, 0, 0.0, kLight, 1.0));
  }
  for (i = 0; i < k; ++i) {
    const bool out = fabs(y[i] - theta * x[i]) > 2;
    outside += out;
    if (out) ox[no] = x[i], oy[no++] = y[i];
    else ix[ni] = x[i], iy[ni++] = y[i];
    if (out && n_labels) {
      /* Alternate label sides to reduce collisions between nearby studies. */
      const double side = (outside % 2 ? 1.0 : -1.0) * 0.06 * xm;
      CHECK(datamunge_plot_text(p, clamp(x[i] + side, 0.1 * xm, 0.9 * xm), y[i] + (y[i] > theta * x[i] ? 0.9 : -0.9),
                                labels[i], kRed, 10, 0.5));
    }
  }
  if (ni) CHECK(datamunge_plot_points(p, ix, ni, iy, ni, NONE, kInk, 4.5));
  if (no) CHECK(datamunge_plot_points(p, ox, no, oy, no, NONE, kRed, 5));
  {
    const double a = theta * xm - 2, b = theta * xm + 2;
    ylo = a < 0.0 ? a : 0.0;
    yhi = 0.0 < b ? b : 0.0;
  }
  for (i = 0; i < k; ++i) ylo = y[i] < ylo ? y[i] : ylo, yhi = yhi < y[i] ? y[i] : yhi;
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Galbraith plot")));
  datamunge_text_snprintf(text, sizeof text, "%zu of %zu studies outside \xc2\xb1" "2 of the common-effect line", outside, k);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(text)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Precision 1/SE")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Standardized effect y/SE")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, xm));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ylo - 0.1 * (yhi - ylo),
                                                 yhi + 0.15 * (yhi - ylo)));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ L'Abbe */

datamunge_status datamunge_stats_plot_labbe(datamunge_plot_PlotBuilder* p, const double* treatment_events, size_t k,
                                           const double* treatment_size, size_t n_treatment_size,
                                           const double* control_events, size_t n_control_events,
                                           const double* control_size, size_t n_control_size, double pooled_ratio,
                                           bool log_scale) {
  static const char* who = "plot_labbe";
  static const double cand[9] = {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0};
  double *buf, *x, *y, *r, nmax = 0, lo, hi, pad;
  size_t i;
  datamunge_status st;
  char text[96];
  if (n_treatment_size != k || n_control_events != k || n_control_size != k || k == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_labbe: four columns of equal, positive length");
  for (i = 0; i < k; ++i) {
    const double s = treatment_size[i] + control_size[i];
    nmax = nmax < s ? s : nmax;
  }
  buf = (double*)datamunge_alloc(3 * k * sizeof *buf);
  if (!buf) return nomem(who);
  x = buf, y = x + k, r = y + k;
  for (i = 0; i < k; ++i) {
    double pt, pc;
    if (!(treatment_size[i] > 0 && control_size[i] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_labbe: arm sizes must be positive");
      goto done;
    }
    if (!(treatment_events[i] >= 0 && treatment_events[i] <= treatment_size[i] && control_events[i] >= 0 &&
          control_events[i] <= control_size[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_labbe: events must lie in [0, size]");
      goto done;
    }
    pt = treatment_events[i] / treatment_size[i], pc = control_events[i] / control_size[i];
    if (log_scale && (pt <= 0 || pc <= 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_labbe: zero risk on a log scale");
      goto done;
    }
    x[i] = log_scale ? log10(pc) : pc, y[i] = log_scale ? log10(pt) : pt;
    r[i] = 3 + 15 * sqrt((treatment_size[i] + control_size[i]) / nmax);
  }
  {
    const double ax = min_of(x, k), ay = min_of(y, k), bx = max_of(x, k), by = max_of(y, k);
    lo = ay < ax ? ay : ax;
    hi = bx < by ? by : bx;
  }
  if (!log_scale) lo = 0;
  pad = 0.06 * (hi - lo);
  lo -= log_scale ? pad : 0, hi += pad;
  {
    const double lx[2] = {lo, hi};
    CHECK(datamunge_plot_line(p, lx, 2, lx, 2, datamunge_text_of("no effect"), kGrey, 1.4));
  }
  if (isfinite(pooled_ratio) && pooled_ratio > 0) {
    datamunge_text_snprintf(text, sizeof text, "pooled risk ratio %.3g", pooled_ratio);
    if (log_scale) {
      const double lx[2] = {lo, hi}, ly[2] = {lo + log10(pooled_ratio), hi + log10(pooled_ratio)};
      CHECK(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(text), kRed, 1.8));
    } else {
      const double a = hi / pooled_ratio, b = hi * pooled_ratio;
      const double lx[2] = {0, a < hi ? a : hi}, ly[2] = {0, b < hi ? b : hi};
      CHECK(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(text), kRed, 1.8));
    }
  }
  CHECK(datamunge_plot_bubbles(p, x, k, y, k, r, k, NONE, rgb(37, 99, 235, 0.35)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("L'Abb\xc3\xa9 plot")));
  CHECK(datamunge_plot_set_text(
      p, DATAMUNGE_PLOT_SUBTITLE,
      datamunge_text_of("circle area proportional to study size; below the diagonal: fewer events with treatment")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL,
                                datamunge_text_of(log_scale ? "Control risk (log10)" : "Control risk")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL,
                                datamunge_text_of(log_scale ? "Treatment risk (log10)" : "Treatment risk")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo, hi));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo, hi));
  if (log_scale) {
    double pos[9];
    char lab[9][16];
    datamunge_text tl[9];
    size_t n = 0;
    for (i = 0; i < 9; ++i)
      if (log10(cand[i]) >= lo && log10(cand[i]) <= hi) {
        pos[n] = log10(cand[i]);
        datamunge_text_snprintf(lab[n], sizeof lab[n], "%g", cand[i]);
        tl[n] = datamunge_text_of(lab[n]);
        ++n;
      }
    CHECK(datamunge_plot_x_ticks(p, pos, n, tl, n));
    CHECK(datamunge_plot_y_ticks(p, pos, n, tl, n));
  }
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ interval rows */

/* Interval rows from top to bottom, a reference line at the full estimate (NaN: none). */
static datamunge_status interval_rows(datamunge_plot_PlotBuilder* p, const strings* names, const double* est,
                                      const double* lower, const double* upper, size_t n, size_t highlight,
                                      double reference, bool ratio_scale) {
  const double top = (double)n, base = 0.3, y1 = top + 0.7;
  double lo = 0, hi = 0, pad, *pos;
  datamunge_text* lab;
  size_t i;
  datamunge_status st;
  pos = (double*)datamunge_alloc((n ? n : 1) * sizeof *pos);
  lab = strings_views(names, true);
  if (!pos || !lab) {
    st = nomem("interval_rows");
    goto done;
  }
  for (i = 0; i < n; ++i) {
    const double y = top - (double)i;
    const datamunge_plot_RGB c = i == highlight ? kRed : kBlue;
    CHECK(datamunge_plot_segments(p, &lower[i], 1, &y, 1, &upper[i], 1, &y, 1, c, 2.0));
    CHECK(datamunge_plot_points(p, &est[i], 1, &y, 1, NONE, c, 5));
    lo = lower[i] < lo ? lower[i] : lo, hi = hi < upper[i] ? upper[i] : hi;
    pos[n - 1 - i] = y;
  }
  {
    const double zero = 0;
    CHECK(datamunge_plot_segments(p, &zero, 1, &base, 1, &zero, 1, &y1, 1, kGrey, 1.0));
  }
  if (isfinite(reference)) {
    CHECK(datamunge_plot_segments(p, &reference, 1, &base, 1, &reference, 1, &y1, 1, rgb(220, 38, 38, 0.45), 1.2));
    lo = reference < lo ? reference : lo, hi = hi < reference ? reference : hi;
  }
  pad = 0.05 * (hi - lo);
  CHECK(datamunge_plot_y_ticks(p, pos, n, lab, n));
  CHECK(left_margin(p, lab, n));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(ratio_scale ? "Ratio (log scale)" : "Effect")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, NONE));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - pad, hi + pad));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.3, top + 0.7));
  if (ratio_scale) CHECK(ratio_ticks(p, lo - pad, hi + pad));
  st = DATAMUNGE_OK;
done:
  datamunge_free(pos);
  datamunge_free(lab);
  return st;
}

datamunge_status datamunge_stats_plot_leave_one_out(datamunge_plot_PlotBuilder* p, const double* effects,
                                                   size_t n_effects, const double* variances, size_t n_variances,
                                                   const datamunge_stats_RandomEffectsOptions* options,
                                                   const datamunge_text* labels, size_t n_labels, bool ratio_scale) {
  static const char* who = "plot_leave_one_out";
  const size_t k = n_effects;
  datamunge_stats_MetaAnalysis all = {0};
  strings names;
  double *buf = NULL, *est, *lo, *hi, *yy, *vv, shift = 0, emin = 1e300, emax = -1e300;
  size_t i, j, worst = 0;
  datamunge_status st;
  char sub[192];
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 3, who));
  DATAMUNGE_TRY(check_labels(n_labels, k, who));
  DATAMUNGE_TRY(datamunge_stats_random_effects_meta(effects, k, variances, k, options, &all));
  if (!strings_init(&names, k)) {
    datamunge_stats_MetaAnalysis_clear(&all);
    return nomem(who);
  }
  buf = (double*)datamunge_alloc(5 * k * sizeof *buf);
  if (!buf) {
    st = nomem(who);
    goto done;
  }
  est = buf, lo = est + k, hi = lo + k, yy = hi + k, vv = yy + k;
  for (i = 0; i < k; ++i) {
    datamunge_stats_MetaAnalysis m = {0};
    size_t n = 0;
    double d;
    for (j = 0; j < k; ++j)
      if (j != i) yy[n] = effects[j], vv[n++] = variances[j];
    CHECK(datamunge_stats_random_effects_meta(yy, n, vv, n, options, &m));
    strings_open(&names);
    datamunge_text_append(&names.b, datamunge_text_of("without "));
    append_label(&names.b, labels, n_labels, i, "Study ");
    strings_close(&names);
    est[i] = m.estimate, lo[i] = m.lower, hi[i] = m.upper;
    datamunge_stats_MetaAnalysis_clear(&m);
    d = fabs(est[i] - all.estimate);
    if (d > shift) shift = d, worst = i;
    emin = est[i] < emin ? est[i] : emin, emax = emax < est[i] ? est[i] : emax;
  }
  if (names.b.failed) {
    st = nomem(who);
    goto done;
  }
  CHECK(interval_rows(p, &names, est, lo, hi, k, worst, all.estimate, ratio_scale));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Leave-one-out meta-analysis")));
  datamunge_text_snprintf(sub, sizeof sub, "all studies %.3g; estimates range %.3g to %.3g; red: largest shift",
                          ratio_scale ? exp(all.estimate) : all.estimate, ratio_scale ? exp(emin) : emin,
                          ratio_scale ? exp(emax) : emax);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  st = DATAMUNGE_OK;
done:
  datamunge_stats_MetaAnalysis_clear(&all);
  strings_free(&names);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_plot_cumulative_meta(datamunge_plot_PlotBuilder* p, const double* effects,
                                                     size_t n_effects, const double* variances, size_t n_variances,
                                                     const datamunge_stats_RandomEffectsOptions* options,
                                                     const datamunge_text* labels, size_t n_labels, bool ratio_scale) {
  static const char* who = "plot_cumulative_meta";
  const size_t k = n_effects;
  strings names;
  double *buf, *est, *lo, *hi, z;
  size_t j, settled;
  datamunge_status st;
  char sub[128];
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, 2, who));
  DATAMUNGE_TRY(check_labels(n_labels, k, who));
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + options->confidence / 2, 0.0, 1.0, &z));
  if (!strings_init(&names, k)) return nomem(who);
  buf = (double*)datamunge_alloc(3 * k * sizeof *buf);
  if (!buf) {
    st = nomem(who);
    goto done;
  }
  est = buf, lo = est + k, hi = lo + k;
  for (j = 0; j < k; ++j) {
    strings_open(&names);
    if (j) datamunge_text_append(&names.b, datamunge_text_of("+ "));
    append_label(&names.b, labels, n_labels, j, "Study ");
    strings_close(&names);
    if (j == 0) {
      const double se = sqrt(variances[0]);
      est[0] = effects[0], lo[0] = effects[0] - z * se, hi[0] = effects[0] + z * se;
      continue;
    }
    {
      datamunge_stats_MetaAnalysis m = {0};
      CHECK(datamunge_stats_random_effects_meta(effects, j + 1, variances, j + 1, options, &m));
      est[j] = m.estimate, lo[j] = m.lower, hi[j] = m.upper;
      datamunge_stats_MetaAnalysis_clear(&m);
    }
  }
  if (names.b.failed) {
    st = nomem(who);
    goto done;
  }
  /* First row from which every interval excludes zero. */
  settled = k;
  for (j = k; j-- > 0;) {
    if (lo[j] > 0 || hi[j] < 0) settled = j;
    else break;
  }
  CHECK(interval_rows(p, &names, est, lo, hi, k, settled, NAN, ratio_scale));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Cumulative meta-analysis")));
  if (settled < k)
    datamunge_text_snprintf(sub, sizeof sub, "red: interval excludes %s from study %zu onwards", ratio_scale ? "1" : "0",
                            settled + 1);
  else
    datamunge_text_snprintf(sub, sizeof sub, "%s",
                            ratio_scale ? "the final interval includes 1" : "the final interval includes 0");
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  st = DATAMUNGE_OK;
done:
  strings_free(&names);
  datamunge_free(buf);
  return st;
}
