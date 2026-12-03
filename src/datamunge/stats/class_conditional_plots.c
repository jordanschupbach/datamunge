/** @file class_conditional_plots.c
 *  @brief Class-conditional distribution panels and the evidence chart.
 */
#include <datamunge/stats/class_conditional_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>

/** @brief pi (std::numbers::pi). */
#define CC_PI 3.141592653589793238462643383279502884

/** @brief Number of density evaluation steps (241 points). */
#define CC_STEPS 240

/** @brief Class colour: the class palette, recycled. */
static datamunge_plot_RGB cc_colour(size_t c) {
  const datamunge_plot_RGB* pal = NULL;
  const size_t n = datamunge_plot_class_palette(&pal);
  return pal[c % n];
}

/** @brief Out-of-memory error. */
static datamunge_status cc_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Sets one text of @p p from @p b and releases @p b. */
static datamunge_status cc_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b, const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return cc_oom(who);
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Explicit y ticks 0, nice, 2 nice, ... up to the peak, labelled with three significant
 *         figures (densities of large-unit predictors are tiny). */
static datamunge_status cc_density_ticks(datamunge_plot_PlotBuilder* p, double peak) {
  const double step = pow(10.0, floor(log10(peak / 4)));
  const double nice = peak / 4 / step < 2 ? step : peak / 4 / step < 5 ? 2 * step : 5 * step;
  datamunge_text_buffer labels = {0};
  double* at = NULL;
  datamunge_text* lab = NULL;
  size_t n = 0, cap = 0, i, off;
  double v;
  datamunge_status st = DATAMUNGE_OK;
  for (v = 0; v <= peak * 1.0001;) {
    if (n == cap) {
      double* grown;
      cap = cap ? 2 * cap : 16;
      grown = (double*)datamunge_realloc(at, cap * sizeof(double));
      if (!grown) {
        st = cc_oom("plot_class_conditionals");
        goto done;
      }
      at = grown;
    }
    at[n++] = v;
    datamunge_text_appendf(&labels, "%.3g", v);
    datamunge_text_append(&labels, datamunge_text_n("", 1)); /* separator */
    if (v + nice == v && v + nice <= peak * 1.0001) {
      /* The C++ loop never ended here (zero or infinite step). */
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_class_conditionals: density scale is degenerate");
      goto done;
    }
    v += nice;
  }
  lab = (datamunge_text*)datamunge_alloc((n ? n : 1) * sizeof(*lab));
  if (!lab || labels.failed) {
    st = cc_oom("plot_class_conditionals");
    goto done;
  }
  for (i = 0, off = 0; i < n; ++i) {
    lab[i] = datamunge_text_of(labels.data + off);
    off += lab[i].size + 1;
  }
  st = datamunge_plot_y_ticks(p, at, n, lab, n);
done:
  datamunge_free(lab);
  datamunge_free(at);
  datamunge_text_buffer_free(&labels);
  return st;
}

datamunge_status datamunge_stats_plot_class_density_panel(datamunge_plot_PlotBuilder* p, const datamunge_text* classes,
                                                         size_t n_classes, const double* mean, const double* sd,
                                                         const datamunge_cvec_f64* rug, bool legend,
                                                         datamunge_text predictor) {
  static const char who[] = "plot_class_conditionals";
  double lo = INFINITY, hi = -INFINITY, peak = 0, var_sum = 0, gap = 0, pooled;
  double xs[CC_STEPS + 1], ys[CC_STEPS + 1];
  double *x0 = NULL, *y0, *y1;
  size_t present = 0, c, a, b, longest = 0;
  int k;
  datamunge_text_buffer sub = {0};
  char fv[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  for (c = 0; c < n_classes; ++c)
    if (!isnan(mean[c])) {
      const double l = mean[c] - 3.5 * sd[c], h = mean[c] + 3.5 * sd[c], top = 1.0 / (sd[c] * sqrt(2 * CC_PI));
      lo = l < lo ? l : lo, hi = hi < h ? h : hi;
      peak = peak < top ? top : peak;
      var_sum += sd[c] * sd[c], ++present;
    }
  for (k = 0; k <= CC_STEPS; ++k) xs[k] = lo + (hi - lo) * k / 240.0;
  for (c = 0; c < n_classes; ++c) {
    if (isnan(mean[c])) continue;
    for (k = 0; k <= CC_STEPS; ++k) {
      const double z = (xs[k] - mean[c]) / sd[c];
      ys[k] = exp(-0.5 * z * z) / (sd[c] * sqrt(2 * CC_PI));
    }
    DATAMUNGE_TRY(datamunge_plot_line(p, xs, CC_STEPS + 1, ys, CC_STEPS + 1, legend ? classes[c] : datamunge_text_of(""),
                                      cc_colour(c), 2.2));
  }
  if (rug) {
    /* Rug: one row of ticks per class below zero. */
    const double h = 0.06 * peak;
    for (c = 0; c < n_classes; ++c) longest = longest < rug[c].size ? rug[c].size : longest;
    if (longest > SIZE_MAX / sizeof(double) / 3) return cc_oom(who);
    x0 = (double*)datamunge_alloc((longest ? 3 * longest : 1) * sizeof(double));
    if (!x0) return cc_oom(who);
    y0 = x0 + longest, y1 = y0 + longest;
    for (c = 0; c < n_classes; ++c) {
      size_t i;
      datamunge_plot_RGB col;
      for (i = 0; i < rug[c].size; ++i) {
        x0[i] = rug[c].data[(ptrdiff_t)i * rug[c].stride];
        y0[i] = -h * ((double)c + 1), y1[i] = -h * ((double)c + 0.25);
      }
      if (rug[c].size == 0) continue;
      col = cc_colour(c);
      col.alpha = 0.6;
      if ((st = datamunge_plot_segments(p, x0, rug[c].size, y0, rug[c].size, x0, rug[c].size, y1, rug[c].size, col,
                                        1.0)) != DATAMUNGE_OK)
        goto done;
    }
  }
  for (a = 0; a < n_classes; ++a)
    for (b = a + 1; b < n_classes; ++b)
      if (!isnan(mean[a]) && !isnan(mean[b])) {
        const double g = fabs(mean[a] - mean[b]);
        gap = gap < g ? g : gap;
      }
  pooled = sqrt(var_sum / (double)(1 < present ? present : 1));
  if ((st = cc_density_ticks(p, peak)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, predictor)) != DATAMUNGE_OK) goto done;
  datamunge_plot_format_value(gap / pooled, 3, fv, sizeof fv);
  datamunge_text_appendf(&sub, "largest mean gap %s pooled SDs", fv);
  if ((st = cc_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, predictor)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("density"));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(x0);
  return st;
}

datamunge_status datamunge_stats_plot_class_level_panel(datamunge_plot_PlotBuilder* p, const datamunge_text* classes,
                                                       size_t n_classes, const datamunge_text* levels, size_t n_levels,
                                                       const size_t* bar_class, const size_t* bar_level,
                                                       const double* bar_probability, size_t n_bars, bool legend,
                                                       datamunge_text predictor) {
  static const char who[] = "plot_class_conditionals";
  const double w = 0.8 / (double)n_classes;
  unsigned char* shown = NULL;
  datamunge_text* names = NULL;
  datamunge_plot_RGB* colours = NULL;
  double* pos = NULL;
  size_t i, c, l, nshown = 0;
  datamunge_status st = DATAMUNGE_OK;
  shown = (unsigned char*)datamunge_alloc(n_classes ? n_classes : 1);
  names = (datamunge_text*)datamunge_alloc((n_classes ? n_classes : 1) * sizeof(*names));
  colours = (datamunge_plot_RGB*)datamunge_alloc((n_classes ? n_classes : 1) * sizeof(*colours));
  pos = (double*)datamunge_alloc((n_levels ? n_levels : 1) * sizeof(double));
  if (!shown || !names || !colours || !pos) {
    st = cc_oom(who);
    goto done;
  }
  for (c = 0; c < n_classes; ++c) shown[c] = 0;
  for (i = 0; i < n_bars; ++i) {
    const double x0 = (double)bar_level[i] - 0.4 + w * (double)bar_class[i], v = bar_probability[i];
    const double px[4] = {x0, x0 + w, x0 + w, x0}, py[4] = {0, 0, v, v};
    if ((st = datamunge_plot_polygon(p, px, 4, py, 4, cc_colour(bar_class[i]), true)) != DATAMUNGE_OK) goto done;
    shown[bar_class[i]] = 1;
  }
  for (c = 0; c < n_classes; ++c)
    if (shown[c]) names[nshown] = classes[c], colours[nshown] = cc_colour(c), ++nshown;
  if (legend && (st = datamunge_plot_legend(p, names, nshown, colours, nshown)) != DATAMUNGE_OK) goto done;
  for (l = 0; l < n_levels; ++l) pos[l] = (double)l;
  if ((st = datamunge_plot_x_ticks(p, pos, n_levels, levels, n_levels)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.6, (double)n_levels - 0.4)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, predictor)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE,
                                    datamunge_text_of("smoothed level probability per class"))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(""))) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("P(level | class)"));
done:
  datamunge_free(pos);
  datamunge_free(colours);
  datamunge_free(names);
  datamunge_free(shown);
  return st;
}

/** @brief Text layer "  <v with sign and two decimals>" in ink at 11 px, left-aligned. */
static datamunge_status cc_value_text(datamunge_plot_PlotBuilder* p, double x, double y, double v) {
  static const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_text_snprintf(buf, sizeof buf, "  %+.2f", v);
  return datamunge_plot_text(p, x, y, datamunge_text_of(buf), ink, 11, 0.0);
}

datamunge_status datamunge_stats_plot_evidence(datamunge_plot_PlotBuilder* p, const datamunge_text* names,
                                               const double* d, size_t n, datamunge_text a, datamunge_text b) {
  static const char who[] = "plot_evidence";
  static const datamunge_plot_RGB ca = {220, 38, 38, 1.0}, cb = {37, 99, 235, 1.0}, grey = DATAMUNGE_STATS_PLOT_GREY,
                                  ink = DATAMUNGE_STATS_PLOT_INK;
  double cum = 0, lo = 0, hi = 0, pad;
  double* at = NULL;
  datamunge_text* labels = NULL;
  datamunge_text_buffer t = {0};
  char fv1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], fv2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t i;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_evidence: no additive terms");
  if (n > SIZE_MAX / sizeof(datamunge_text) - 1) return cc_oom(who);
  at = (double*)datamunge_alloc((n + 1) * sizeof(double));
  labels = (datamunge_text*)datamunge_alloc((n + 1) * sizeof(*labels));
  if (!at || !labels) {
    st = cc_oom(who);
    goto done;
  }
  /* Rows top to bottom: terms, then the total; row i sits at y = n - i. */
  for (i = 0; i < n; ++i) {
    const double y = (double)(n - i), next = cum + d[i];
    const double px[4] = {cum, next, next, cum}, py[4] = {y - 0.35, y - 0.35, y + 0.35, y + 0.35};
    if ((st = datamunge_plot_polygon(p, px, 4, py, 4, d[i] >= 0 ? ca : cb, true)) != DATAMUNGE_OK) goto done;
    if (i + 1 < n) {
      const double sx[1] = {next}, sy0[1] = {y - 0.35}, sy1[1] = {y - 0.65};
      if ((st = datamunge_plot_segments(p, sx, 1, sy0, 1, sx, 1, sy1, 1, grey, 1.0)) != DATAMUNGE_OK) goto done;
    }
    if ((st = cc_value_text(p, cum < next ? next : cum, y, d[i])) != DATAMUNGE_OK) goto done;
    cum = next, lo = cum < lo ? cum : lo, hi = hi < cum ? cum : hi;
  }
  {
    const double px[4] = {0, cum, cum, 0}, py[4] = {-0.35, -0.35, 0.35, 0.35};
    if ((st = datamunge_plot_polygon(p, px, 4, py, 4, cum >= 0 ? ca : cb, true)) != DATAMUNGE_OK) goto done;
  }
  if ((st = cc_value_text(p, 0.0 < cum ? cum : 0.0, 0, cum)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline_v(p, 0.0, ink, 1.0)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) at[i] = (double)(n - i), labels[i] = names[i];
  at[n] = 0, labels[n] = datamunge_text_of("log posterior odds");
  /* Headroom above the first bar keeps the top-right legend clear of the bars and labels. */
  if ((st = datamunge_plot_y_ticks(p, at, n + 1, labels, n + 1)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.7, (double)n + 1.9)) !=
      DATAMUNGE_OK)
    goto done;
  pad = 0.18 * (1e-9 < hi - lo ? hi - lo : 1e-9);
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - 0.05 * pad, hi + pad)) !=
      DATAMUNGE_OK)
    goto done;
  {
    datamunge_text_buffer fa = {0}, fb = {0};
    datamunge_text leg[2];
    const datamunge_plot_RGB cols[2] = {ca, cb};
    datamunge_text_appendf(&fa, "favours ");
    datamunge_text_append(&fa, a);
    datamunge_text_appendf(&fb, "favours ");
    datamunge_text_append(&fb, b);
    if (fa.failed || fb.failed) st = cc_oom(who);
    else {
      leg[0] = datamunge_text_n(fa.data, fa.size), leg[1] = datamunge_text_n(fb.data, fb.size);
      st = datamunge_plot_legend(p, leg, 2, cols, 2);
    }
    datamunge_text_buffer_free(&fa);
    datamunge_text_buffer_free(&fb);
    if (st != DATAMUNGE_OK) goto done;
  }
  datamunge_text_appendf(&t, "Evidence for ");
  datamunge_text_append(&t, a);
  datamunge_text_appendf(&t, " against ");
  datamunge_text_append(&t, b);
  if ((st = cc_set_buffer(p, DATAMUNGE_PLOT_TITLE, &t, who)) != DATAMUNGE_OK) goto done;
  datamunge_plot_format_value(cum, 3, fv1, sizeof fv1);
  datamunge_plot_format_value(exp(cum), 3, fv2, sizeof fv2);
  datamunge_text_appendf(&t, "log odds ");
  datamunge_text_append(&t, a);
  datamunge_text_appendf(&t, " : ");
  datamunge_text_append(&t, b);
  datamunge_text_appendf(&t, " = %s (posterior ratio %s)", fv1, fv2);
  if ((st = cc_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("cumulative log odds"))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(""))) != DATAMUNGE_OK) goto done;
  st = datamunge_stats_detail_fit_row_labels(p, labels, n + 1, true);
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(labels);
  datamunge_free(at);
  return st;
}
