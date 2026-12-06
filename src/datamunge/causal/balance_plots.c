/** @file balance_plots.c
 *  @brief Covariate balance, propensity-score overlap and weights. */
#include <datamunge/causal/balance_plots.h>

#include <datamunge/base/alloc.h>
#include <fenv.h>
#include <math.h>

/** @brief Matching-stage colors in display order. */
static const datamunge_plot_RGB stages[] = {
    {220, 38, 38, 1}, {37, 99, 235, 1}, {22, 163, 74, 1}, {217, 119, 6, 1}, {124, 58, 237, 1},
};
/** @brief Dark reference-line and outline color. */
static const datamunge_plot_RGB ink = {17, 24, 39, 1};
/** @brief Threshold-line color. */
static const datamunge_plot_RGB grey = {107, 114, 128, 1};
/** @brief Muted reference and connector color. */
static const datamunge_plot_RGB light = {156, 163, 175, .8};
/** @brief Red truncation lines and control labels. */
static const datamunge_plot_RGB red = {220, 38, 38, 1};
/** @brief Blue treated labels. */
static const datamunge_plot_RGB blue = {37, 99, 235, 1};

/** @brief Reports a balance-plot allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "causal balance plots: out of memory");
}

/** @brief Checks one 0/1 indicator per sample unit and representation of both groups. */
static datamunge_status check_groups(size_t n, const int* treatment, size_t n_treatment, const char* who) {
  if (n != n_treatment || (n && !treatment))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one treatment indicator per unit", who);
  bool seen[2] = {false, false};
  for (size_t i = 0; i < n; ++i) {
    const int a = treatment[i];
    if (a != 0 && a != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: treatment must be 0 or 1", who);
    seen[a] = true;
  }
  if (!seen[0] || !seen[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: both groups must be present", who);
  return DATAMUNGE_OK;
}

/** @brief Appends formatted label text with the legacy nearest-rounding policy. */
static void append_format(datamunge_text_buffer* buffer, const char* format, ...) {
#ifdef FE_TONEAREST
  const int rounding = fegetround();
  const bool changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
#endif
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(buffer, format, args);
  va_end(args);
#ifdef FE_TONEAREST
  if (changed) fesetround(rounding);
#endif
}

/** @brief Sets a panel's labels and intervals in the original setter order. */
static datamunge_status finish_plot(datamunge_plot_PlotBuilder* plot, const char* title,
    datamunge_text subtitle, datamunge_text x_label, const char* y_label,
    double xlo, double xhi, double ylo, double yhi) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, subtitle));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y_label)));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, xlo, xhi));
  return datamunge_plot_PlotSettings_set_y_limits(settings, ylo, yhi);
}

/** @brief Draws every balance sample and marks its largest standardized difference. */
static datamunge_status draw_balance(datamunge_plot_PlotBuilder* smd, datamunge_plot_PlotBuilder* vr,
    const datamunge_causal_BalanceView* samples, size_t count, const datamunge_text* names,
    const datamunge_text* ticks, size_t n, double threshold, double* work, datamunge_text_buffer* subtitle,
    datamunge_text_buffer* axis) {
  DATAMUNGE_TRY(datamunge_plot_abline_v(smd, threshold, grey, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(smd, 0, light, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(vr, 0, light, 1));
  const double log_two = 0x1.34413509f79ffp-2; /* Nearest double to log10(2). */
  DATAMUNGE_TRY(datamunge_plot_abline_v(vr, log_two, grey, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(vr, -log_two, grey, 1));

  double* x = work;
  double* y = x + n;
  double* vx = y + n;
  double* vy = vx + n;
  double* first = vy + n;
  double top = threshold, vlim = log_two * 1.2;
  bool any_vr = false;
  datamunge_text_append(subtitle, datamunge_text_of("largest |SMD|: "));
  for (size_t s = 0; s < count; ++s) {
    const datamunge_cvec_f64 differences = samples[s].standardized_difference;
    const datamunge_cvec_f64 ratios = samples[s].variance_ratio;
    size_t have_ratio = 0;
    double worst = 0;
    for (size_t j = 0; j < n; ++j) {
      y[j] = (double)(n - 1 - j);
      x[j] = fabs(datamunge_cvec_f64_get(differences, j));
      if (!s) first[j] = x[j];
      if (x[j] > worst) worst = x[j];
      if (!ratios.size) continue;
      const double ratio = datamunge_cvec_f64_get(ratios, j);
      if (isfinite(ratio) && ratio > 0) {
        vx[have_ratio] = log10(ratio);
        vy[have_ratio] = y[j];
        const double limit = fabs(vx[have_ratio++]) * 1.1;
        if (limit > vlim) vlim = limit;
      }
    }
    if (worst > top) top = worst;
    const datamunge_plot_RGB color = stages[s % (sizeof(stages) / sizeof(stages[0]))];
    if (s && s + 1 == count)
      DATAMUNGE_TRY(datamunge_plot_segments(smd, first, n, y, n, x, n, y, n, light, 1));
    DATAMUNGE_TRY(datamunge_plot_points(smd, x, n, y, n, names[s], color, 5.5));
    if (have_ratio) {
      DATAMUNGE_TRY(datamunge_plot_points(vr, vx, have_ratio, vy, have_ratio, names[s], color, 5.5));
      any_vr = true;
    }
    if (s) datamunge_text_append(subtitle, datamunge_text_of(", "));
    datamunge_text_append(subtitle, names[s]);
    append_format(subtitle, " %.3f", worst);
  }
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(smd, ticks, n));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(vr, ticks, n));
  append_format(axis, "|SMD| (line: %g)", threshold);
  if (axis->failed || subtitle->failed) return no_memory();
  const double yhi = (double)n - 0.4 + 0.45 * (double)count;
  DATAMUNGE_TRY(finish_plot(smd, "Standardized mean differences", datamunge_text_n(subtitle->data, subtitle->size),
      datamunge_text_n(axis->data, axis->size), "", 0, top * 1.12, -0.6, yhi));
  return finish_plot(vr, "Variance ratios",
      datamunge_text_of(any_vr ? "treated / control, log scale; lines at 1/2 and 2" : "no continuous covariates"),
      datamunge_text_of("log10 variance ratio"), "", -vlim, vlim, -0.6, yhi);
}

datamunge_status datamunge_causal_plot_balance(datamunge_plot_PlotBuilder* differences,
    datamunge_plot_PlotBuilder* ratios, const datamunge_causal_BalanceView* samples, size_t n_samples,
    const datamunge_text* sample_names, size_t n_names, const datamunge_text* covariates, size_t n_covariates,
    double threshold) {
  if (!n_samples || n_names != n_samples || !samples || !sample_names)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance: one name per balance summary");
  if (!differences || !ratios || (n_covariates && !covariates))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance: missing plot or covariates");
  for (size_t i = 0; i < n_samples; ++i) {
    const datamunge_cvec_f64 sd = samples[i].standardized_difference, vr = samples[i].variance_ratio;
    if (sd.size != n_covariates || (sd.size && !sd.data) || (vr.size && (vr.size != n_covariates || !vr.data)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance: summaries must have one value per covariate");
    if (sample_names[i].size && !sample_names[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance: invalid sample name");
  }
  for (size_t i = 0; i < n_covariates; ++i)
    if (covariates[i].size && !covariates[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance: invalid covariate name");

  double* work = datamunge_calloc(n_covariates ? n_covariates : 1, 5 * sizeof(double));
  datamunge_text* ticks = datamunge_calloc(n_covariates, sizeof(*ticks));
  datamunge_text_buffer subtitle = {0}, axis = {0};
  datamunge_status status;
  if (work && ticks) {
    for (size_t j = 0; j < n_covariates; ++j) ticks[n_covariates - 1 - j] = covariates[j];
    status = draw_balance(differences, ratios, samples, n_samples, sample_names, ticks, n_covariates, threshold,
                          work, &subtitle, &axis);
  } else {
    status = no_memory();
  }
  datamunge_text_buffer_free(&subtitle);
  datamunge_text_buffer_free(&axis);
  datamunge_free(ticks);
  datamunge_free(work);
  return status;
}

/** @brief Draws the mirrored histograms and an optional weighted-control trace. */
static datamunge_status draw_overlap(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 scores,
    const int* treatment, datamunge_cvec_f64 weights, size_t bins, double* work, datamunge_text_buffer* subtitle) {
  double* treated = work;
  double* control = treated + bins;
  double* weighted = weights.size ? control + bins : NULL;
  double lo[2] = {1.0, 1.0}, hi[2] = {0.0, 0.0};
  double nt = 0, nc = 0, wsum = 0;
  for (size_t i = 0; i < scores.size; ++i) {
    const double e = datamunge_cvec_f64_get(scores, i);
    const size_t index = (size_t)(e * (double)bins);
    const size_t b = index < bins ? index : bins - 1;
    const int a = treatment[i];
    if (e < lo[a]) lo[a] = e;
    if (e > hi[a]) hi[a] = e;
    if (a) {
      treated[b] += 1;
      nt += 1;
    } else {
      control[b] += 1;
      nc += 1;
      if (weighted) {
        const double w = datamunge_cvec_f64_get(weights, i);
        weighted[b] += w;
        wsum += w;
      }
    }
  }
  size_t t_out = 0, c_out = 0;
  for (size_t i = 0; i < scores.size; ++i) {
    const double e = datamunge_cvec_f64_get(scores, i);
    if (treatment[i]) t_out += e < lo[0] || e > hi[0];
    else c_out += e < lo[1] || e > hi[1];
  }
  const double width = 1.0 / (double)bins;
  double top = 0, bottom = 0;
  for (size_t b = 0; b < bins; ++b) {
    const double a = width * (double)b, e = a + width;
    const double ht = treated[b] / (nt * width), hc = control[b] / (nc * width);
    const double x[] = {a, e, e, a};
    if (ht > 0)
      DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, (const double[]){0, 0, ht, ht}, 4,
          (datamunge_plot_RGB){37, 99, 235, .65}, true));
    if (hc > 0)
      DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, (const double[]){0, 0, -hc, -hc}, 4,
          (datamunge_plot_RGB){220, 38, 38, .55}, true));
    if (ht > top) top = ht;
    if (hc > bottom) bottom = hc;
  }
  if (weighted && wsum > 0) {
    double* x = weighted + bins;
    double* y = x + 2 * bins;
    for (size_t b = 0; b < bins; ++b) {
      const double a = width * (double)b, h = -weighted[b] / (wsum * width);
      x[2 * b] = a;
      x[2 * b + 1] = a + width;
      y[2 * b] = y[2 * b + 1] = h;
      if (-h > bottom) bottom = -h;
    }
    DATAMUNGE_TRY(datamunge_plot_line(plot, x, 2 * bins, y, 2 * bins,
        datamunge_text_of("weighted controls"), ink, 1.6));
  }
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, ink, 1));
  DATAMUNGE_TRY(datamunge_plot_text(plot, .02, top * 1.08, datamunge_text_of("treated"), blue, 13, .5));
  DATAMUNGE_TRY(datamunge_plot_text(plot, .02, -bottom * 1.08, datamunge_text_of("controls"), red, 13, .5));
  append_format(subtitle, "outside the other group's range: %zu treated, %zu controls", t_out, c_out);
  if (subtitle->failed) return no_memory();
  return finish_plot(plot, "Propensity-score overlap", datamunge_text_n(subtitle->data, subtitle->size),
      datamunge_text_of("Propensity score"), "Density (controls below the axis)", 0, 1, -bottom * 1.2, top * 1.2);
}

datamunge_status datamunge_causal_plot_propensity_overlap(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 propensity, const int* treatment, size_t n_treatment, datamunge_cvec_f64 weights, size_t bins) {
  DATAMUNGE_TRY(check_groups(propensity.size, treatment, n_treatment, "plot_propensity_overlap"));
  if (!bins) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_propensity_overlap: need at least one bin");
  if (weights.size && (weights.size != propensity.size || !weights.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_propensity_overlap: one weight per unit");
  if (!plot || !propensity.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_propensity_overlap: missing input");
  for (size_t i = 0; i < propensity.size; ++i) {
    const double e = datamunge_cvec_f64_get(propensity, i);
    if (!(e >= 0 && e <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_propensity_overlap: scores must lie in [0, 1]");
  }
  double* work = datamunge_calloc(bins, (weights.size ? 7 : 2) * sizeof(double));
  if (!work) return no_memory();
  datamunge_text_buffer subtitle = {0};
  const datamunge_status status = draw_overlap(plot, propensity, treatment, weights, bins, work, &subtitle);
  datamunge_text_buffer_free(&subtitle);
  datamunge_free(work);
  return status;
}

/** @brief Appends a short weight or effective sample size, using the previous display precision. */
static void short_number(datamunge_text_buffer* subtitle, double value) {
  append_format(subtitle, value >= 100 ? "%.0f" : "%.3g", value);
}

/** @brief Collects and displays positive weights, effective sample sizes and truncation lines. */
static datamunge_status draw_weights(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 weights,
    const int* treatment, datamunge_cvec_f64 truncation, double* work, datamunge_text_buffer* subtitle) {
  const size_t n = weights.size;
  size_t count[2] = {0, 0};
  double sum[2] = {0, 0}, squares[2] = {0, 0};
  double* x[] = {work, work + n};
  double* y[] = {work + 2 * n, work + 3 * n};
  double lo = 1e300, hi = -1e300;
  for (size_t i = 0; i < n; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i);
    if (!(w >= 0) || !isfinite(w))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weights: weights must be finite and nonnegative");
    if (w == 0) continue;
    const int a = treatment[i];
    sum[a] += w;
    squares[a] += w * w;
    const size_t k = count[a]++;
    const double log_weight = log10(w);
    const double jitter = fmod((double)i * 0.6180339887498949, 1.0) - .5;
    x[a][k] = log_weight;
    y[a][k] = (double)a + .6 * jitter;
    if (log_weight < lo) lo = log_weight;
    if (log_weight > hi) hi = log_weight;
  }
  if (!count[0] || !count[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weights: each group needs a positive weight");
  DATAMUNGE_TRY(datamunge_plot_points(plot, x[1], count[1], y[1], count[1], datamunge_text_of(NULL),
      (datamunge_plot_RGB){37, 99, 235, .45}, 3));
  DATAMUNGE_TRY(datamunge_plot_points(plot, x[0], count[0], y[0], count[0], datamunge_text_of(NULL),
      (datamunge_plot_RGB){220, 38, 38, .45}, 3));
  datamunge_text_append(subtitle, datamunge_text_of("ESS: treated "));
  short_number(subtitle, sum[1] * sum[1] / squares[1]);
  append_format(subtitle, " of %zu, controls ", count[1]);
  short_number(subtitle, sum[0] * sum[0] / squares[0]);
  append_format(subtitle, " of %zu", count[0]);
  for (size_t i = 0; i < truncation.size; ++i) {
    const double t = datamunge_cvec_f64_get(truncation, i);
    if (!(t > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weights: truncation points must be positive");
    const double value = log10(t);
    DATAMUNGE_TRY(datamunge_plot_abline_v(plot, value, red, 1.2));
    size_t above = 0;
    for (size_t j = 0; j < n; ++j) above += datamunge_cvec_f64_get(weights, j) > t;
    append_format(subtitle, "; %zu above ", above);
    short_number(subtitle, t);
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  const datamunge_text ticks[] = {datamunge_text_of("controls"), datamunge_text_of("treated")};
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(plot, ticks, 2));
  const double span_padding = .05 * (hi - lo);
  const double pad = span_padding > .1 ? span_padding : .1;
  if (subtitle->failed) return no_memory();
  return finish_plot(plot, "Weight distribution", datamunge_text_n(subtitle->data, subtitle->size),
      datamunge_text_of("log10 weight"), "", lo - pad, hi + pad, -.6, 1.6);
}

datamunge_status datamunge_causal_plot_weights(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 weights, const int* treatment, size_t n_treatment, datamunge_cvec_f64 truncation) {
  DATAMUNGE_TRY(check_groups(weights.size, treatment, n_treatment, "plot_weights"));
  if (!plot || !weights.data || (truncation.size && !truncation.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weights: missing input");
  double* work = datamunge_calloc(weights.size, 4 * sizeof(double));
  if (!work) return no_memory();
  datamunge_text_buffer subtitle = {0};
  const datamunge_status status = draw_weights(plot, weights, treatment, truncation, work, &subtitle);
  datamunge_text_buffer_free(&subtitle);
  datamunge_free(work);
  return status;
}
