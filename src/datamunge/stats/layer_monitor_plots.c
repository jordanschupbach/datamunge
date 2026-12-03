/** @file layer_monitor_plots.c
 *  @brief Gradient flow, update ratios and per-layer histograms.
 */
#include <datamunge/stats/layer_monitor_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one text of @p p from @p b and releases @p b. */
static datamunge_status lm_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "layer monitor plots: out of memory");
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Error with "<who>: <what>". */
static datamunge_status lm_bad(const char* who, const char* what) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s", who, what);
}

/** @brief Layer @p i of @p n coloured along the sequential ramp, light (input) to dark (output). */
static datamunge_status lm_layer_colour(const datamunge_plot_RGB* viridis, size_t i, size_t n,
                                        datamunge_plot_RGB* out) {
  datamunge_plot_ColorScale scale;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(0.0, 1.0, viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &scale));
  return datamunge_plot_ColorScale_color(&scale, n > 1 ? 0.15 + 0.8 * (double)i / (double)(n - 1) : 0.6, out);
}

/** @brief Sets custom y ticks from log10_ticks(lo, hi). */
static datamunge_status lm_log_ticks(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  datamunge_plot_AxisTicks t = {NULL, NULL, 0};
  datamunge_text* labels = NULL;
  datamunge_status st;
  size_t i;
  DATAMUNGE_TRY(datamunge_plot_log10_ticks(lo, hi, &t));
  labels = (datamunge_text*)datamunge_alloc((t.n ? t.n : 1) * sizeof(*labels));
  if (!labels) {
    datamunge_plot_AxisTicks_free(&t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "layer monitor plots: out of memory");
  }
  for (i = 0; i < t.n; ++i) labels[i] = datamunge_text_of(t.labels[i]);
  st = datamunge_plot_y_ticks(p, t.positions, t.n, labels, t.n);
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&t);
  return st;
}

/** @brief Validates and draws one log10 line per layer with log ticks and limits. */
static datamunge_status lm_log_lines(datamunge_plot_PlotBuilder* p, const double* steps, size_t n_steps,
                                     const datamunge_stats_LayerTrace* layers, size_t n_layers, const char* who) {
  datamunge_plot_RGB viridis[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];
  double lo = 1e300, hi = 0, a, b, span;
  double* y = NULL;
  size_t q, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n_layers == 0) return lm_bad(who, "no layers");
  for (q = 0; q < n_layers; ++q) {
    if (layers[q].n_values != n_steps || n_steps == 0) return lm_bad(who, "one value per step");
    for (i = 0; i < layers[q].n_values; ++i) {
      const double v = layers[q].values[i];
      if (!(v > 0) || !isfinite(v)) return lm_bad(who, "values must be positive and finite");
      lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
  }
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, viridis));
  y = (double*)datamunge_alloc(n_steps * sizeof(double));
  if (!y) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
  for (q = 0; q < n_layers; ++q) {
    datamunge_plot_RGB c;
    for (i = 0; i < n_steps; ++i) y[i] = log10(layers[q].values[i]);
    if ((st = lm_layer_colour(viridis, q, n_layers, &c)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_line(p, steps, n_steps, y, n_steps, layers[q].name, c, 2.0)) != DATAMUNGE_OK) goto done;
  }
  if ((st = lm_log_ticks(p, lo, hi)) != DATAMUNGE_OK) goto done;
  a = log10(lo), b = log10(hi), span = b - a > 0 ? b - a : 1.0;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), a - 0.05 * span, b + 0.45 * span);
done:
  datamunge_free(y);
  return st;
}

/** @brief Indices of the largest and smallest last value (first of ties). */
static void lm_extremes(const datamunge_stats_LayerTrace* layers, size_t n_layers, size_t last, size_t* big,
                        size_t* small) {
  size_t q;
  *big = 0, *small = 0;
  for (q = 0; q < n_layers; ++q) {
    if (layers[q].values[last] > layers[*big].values[last]) *big = q;
    if (layers[q].values[last] < layers[*small].values[last]) *small = q;
  }
}

datamunge_status datamunge_stats_plot_gradient_flow(datamunge_plot_PlotBuilder* p, const double* steps, size_t n_steps,
                                                    const datamunge_stats_LayerTrace* layers, size_t n_layers,
                                                    datamunge_text title) {
  datamunge_text_buffer sub = {0};
  char step[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t big, small, last;
  double vb, vs;
  DATAMUNGE_TRY(lm_log_lines(p, steps, n_steps, layers, n_layers, "plot_gradient_flow"));
  last = n_steps - 1;
  lm_extremes(layers, n_layers, last, &big, &small);
  vb = layers[big].values[last], vs = layers[small].values[last];
  datamunge_plot_format_value(steps[last], 6, step, sizeof step);
  datamunge_text_appendf(&sub, "at step %s: largest ", step);
  datamunge_text_append(&sub, layers[big].name);
  datamunge_text_appendf(&sub, " %.3g, smallest ", vb);
  datamunge_text_append(&sub, layers[small].name);
  datamunge_text_appendf(&sub, " %.3g (ratio %.3g)", vs, vb / vs);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(lm_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("step")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("gradient norm (log scale)"));
}

datamunge_status datamunge_stats_plot_update_ratios(datamunge_plot_PlotBuilder* p, const double* steps, size_t n_steps,
                                                    const datamunge_stats_LayerTrace* layers, size_t n_layers,
                                                    double reference, datamunge_text title) {
  static const datamunge_plot_RGB slate = {100, 116, 139, 1.0};
  datamunge_text_buffer sub = {0};
  char step[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t big, small, last, q, i;
  DATAMUNGE_TRY(lm_log_lines(p, steps, n_steps, layers, n_layers, "plot_update_ratios"));
  last = n_steps - 1;
  lm_extremes(layers, n_layers, last, &big, &small);
  datamunge_plot_format_value(steps[last], 6, step, sizeof step);
  datamunge_text_appendf(&sub, "at step %s: ", step);
  datamunge_text_append(&sub, layers[small].name);
  datamunge_text_appendf(&sub, " %.3g to ", layers[small].values[last]);
  datamunge_text_append(&sub, layers[big].name);
  datamunge_text_appendf(&sub, " %.3g", layers[big].values[last]);
  if (reference > 0) {
    const double rx[2] = {steps[0], steps[last]}, ry[2] = {log10(reference), log10(reference)};
    double lo, hi, lov, hiv;
    datamunge_status st = datamunge_plot_line(p, rx, 2, ry, 2, datamunge_text_of("reference"), slate, 1.2);
    if (st != DATAMUNGE_OK) {
      datamunge_text_buffer_free(&sub);
      return st;
    }
    datamunge_text_appendf(&sub, "; reference %.3g", reference);
    /* Make sure the reference is inside the view. */
    lo = log10(reference), hi = lo;
    for (q = 0; q < n_layers; ++q)
      for (i = 0; i < layers[q].n_values; ++i) {
        const double l = log10(layers[q].values[i]);
        lo = l < lo ? l : lo;
        hi = hi < l ? l : hi;
      }
    lov = pow(10.0, lo), hiv = pow(10.0, hi);
    if ((st = lm_log_ticks(p, lov, hiv)) != DATAMUNGE_OK ||
        (st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo + 1e-12),
                                                       hi + 0.45 * (hi - lo + 1e-12))) != DATAMUNGE_OK) {
      datamunge_text_buffer_free(&sub);
      return st;
    }
  }
  if (sub.failed) {
    datamunge_text_buffer_free(&sub);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_update_ratios: out of memory");
  }
  {
    datamunge_status st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title);
    if (st != DATAMUNGE_OK) {
      datamunge_text_buffer_free(&sub);
      return st;
    }
  }
  DATAMUNGE_TRY(lm_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("step")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("|update| / |weight| (log scale)"));
}

/** @brief Draws the histogram panel of layer @p l. */
static datamunge_status lm_histogram_panel(datamunge_plot_PlotBuilder* p, size_t l, datamunge_text name,
                                           const datamunge_stats_LayerSnapshot* snaps, size_t n_snaps,
                                           const size_t* units, size_t n_units, size_t bins,
                                           datamunge_text value_label, double* c, double* x, double* y) {
  const datamunge_plot_RGB* pal = NULL;
  const size_t npal = datamunge_plot_class_palette(&pal);
  datamunge_text_buffer zero_part = {0}, dead_part = {0}, sub = {0};
  double lo = 1e300, hi = -1e300, w, top = 0;
  size_t U = 0, q, i, b;
  datamunge_status st = DATAMUNGE_OK;
  for (q = 0; q < n_snaps; ++q) {
    const datamunge_cvec_f64 v = snaps[q].layers[l];
    for (i = 0; i < v.size; ++i) {
      const double a = v.data[(ptrdiff_t)i * v.stride];
      lo = a < lo ? a : lo, hi = hi < a ? a : hi;
    }
  }
  if (hi <= lo) hi = lo + 1;
  w = (hi - lo) / (double)bins;
  datamunge_text_appendf(&zero_part, "zero");
  datamunge_text_appendf(&dead_part, "dead");
  for (q = 0; q < n_snaps; ++q) {
    const datamunge_cvec_f64 v = snaps[q].layers[l];
    size_t zeros = 0, m = 0;
    for (b = 0; b < bins; ++b) c[b] = 0.0;
    for (i = 0; i < v.size; ++i) {
      const double a = v.data[(ptrdiff_t)i * v.stride];
      const size_t k = (size_t)floor((a - lo) / w);
      ++c[k < bins - 1 ? k : bins - 1];
      zeros += a == 0.0;
    }
    /* Outline histogram: a step line through the bin edges. */
    x[m] = lo, y[m] = 0.0, ++m;
    for (b = 0; b < bins; ++b) {
      const double d = c[b] / ((double)v.size * w);
      top = top < d ? d : top;
      x[m] = lo + (double)b * w, y[m] = d, ++m;
      x[m] = lo + (double)(b + 1) * w, y[m] = d, ++m;
    }
    x[m] = hi, y[m] = 0.0, ++m;
    if ((st = datamunge_plot_line(p, x, m, y, m, snaps[q].label, pal[q % npal], 1.8)) != DATAMUNGE_OK) goto done;
    datamunge_text_appendf(&zero_part, "%s %.1f%%", q ? " \xe2\x86\x92" : "", 100.0 * (double)zeros / (double)v.size);
    if (n_units) {
      size_t N, u, dead = 0;
      U = units[l];
      N = v.size / U;
      for (u = 0; u < U; ++u) {
        int any = 0;
        for (i = 0; i < N && !any; ++i) any = v.data[(ptrdiff_t)(i * U + u) * v.stride] > 0;
        dead += !any;
      }
      datamunge_text_appendf(&dead_part, "%s %zu", q ? " \xe2\x86\x92" : "", dead);
    }
  }
  if (zero_part.failed || dead_part.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_layer_histograms: out of memory");
    goto done;
  }
  datamunge_text_append(&sub, datamunge_text_n(zero_part.data, zero_part.size));
  if (n_units) {
    datamunge_text_appendf(&sub, "; ");
    datamunge_text_append(&sub, datamunge_text_n(dead_part.data, dead_part.size));
    datamunge_text_appendf(&sub, " of %zu", U);
  }
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, 1.45 * (top > 0 ? top : 1.0))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, name)) != DATAMUNGE_OK) goto done;
  if ((st = lm_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, value_label)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("density"));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_text_buffer_free(&dead_part);
  datamunge_text_buffer_free(&zero_part);
  return st;
}

datamunge_status datamunge_stats_plot_layer_histograms(datamunge_plot_PlotBuilder* const* panels,
                                                       const datamunge_text* names, size_t n_names,
                                                       const datamunge_stats_LayerSnapshot* snaps, size_t n_snaps,
                                                       const size_t* units, size_t n_units, size_t bins,
                                                       datamunge_text value_label) {
  static const char who[] = "plot_layer_histograms";
  double *c = NULL, *x = NULL, *y = NULL;
  size_t q, l, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n_names == 0 || n_snaps == 0) return lm_bad(who, "need layers and snapshots");
  if (bins == 0) return lm_bad(who, "bins must be positive");
  if (n_units && n_units != n_names) return lm_bad(who, "one unit count per layer");
  for (q = 0; q < n_snaps; ++q) {
    if (snaps[q].n_layers != n_names) return lm_bad(who, "one value list per layer in every snapshot");
    for (l = 0; l < n_names; ++l) {
      const datamunge_cvec_f64 v = snaps[q].layers[l];
      if (v.size == 0) return lm_bad(who, "empty value list");
      if (n_units && (units[l] == 0 || v.size % units[l] != 0))
        return lm_bad(who, "values are not samples \xc3\x97 units");
      for (i = 0; i < v.size; ++i)
        if (!isfinite(v.data[(ptrdiff_t)i * v.stride])) return lm_bad(who, "values must be finite");
    }
  }
  if (bins > (SIZE_MAX / sizeof(double) - 2) / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
  c = (double*)datamunge_alloc(bins * sizeof(double));
  x = (double*)datamunge_alloc((2 * bins + 2) * sizeof(double));
  y = (double*)datamunge_alloc((2 * bins + 2) * sizeof(double));
  if (!c || !x || !y) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
    goto done;
  }
  for (l = 0; l < n_names && st == DATAMUNGE_OK; ++l)
    st = lm_histogram_panel(panels[l], l, names[l], snaps, n_snaps, units, n_units, bins, value_label, c, x, y);
done:
  datamunge_free(y);
  datamunge_free(x);
  datamunge_free(c);
  return st;
}
