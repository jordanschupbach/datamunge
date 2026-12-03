/** @file survey_plots.c
 *  @brief Domain estimate and calibration weight displays (C port of survey_plots.cpp).
 */
#include <datamunge/stats/survey_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kRed = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

static datamunge_status no_memory(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** Stable merge sort of doubles by <. */
static void merge_sort(double* a, double* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) tmp[k++] = a[r] < a[l] ? a[r++] : a[l++];
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof(double));
  }
}

static datamunge_status seg1(datamunge_plot_PlotBuilder* p, double x0, double y0, double x1, double y1,
                             datamunge_plot_RGB c, double w) {
  return datamunge_plot_segments(p, &x0, 1, &y0, 1, &x1, 1, &y1, 1, c, w);
}

static datamunge_status pt1(datamunge_plot_PlotBuilder* p, double x, double y, datamunge_plot_RGB c, double s) {
  const datamunge_text empty = {"", 0};
  return datamunge_plot_points(p, &x, 1, &y, 1, empty, c, s);
}

datamunge_status datamunge_stats_plot_survey_domains(datamunge_plot_PlotBuilder* p,
                                                    const datamunge_stats_SurveyDesign* design, const double* y,
                                                    size_t ny, const bool* const* domains, const size_t* domain_sizes,
                                                    size_t k, const datamunge_text* names, size_t n_names,
                                                    const double* truth, size_t n_truth, datamunge_text x_label) {
  static const char who[] = "plot_survey_domains";
  datamunge_stats_SurveyDesign naive;
  double *deff = NULL, *tmp = NULL, *pos = NULL;
  char** owned = NULL;
  datamunge_text* lab = NULL;
  datamunge_text_buffer t = {0};
  size_t d, nd = 0, longest = 0;
  double lo = 1e300, hi = -1e300, med, pad;
  datamunge_status st;
  if (k == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: no domains");
  if (n_names != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: one name per domain");
  if (n_truth != 0 && n_truth != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: one true value per domain");
  if (design->weight_count != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: one weight per unit");
  memset(&naive, 0, sizeof naive);
  naive.weights = design->weights, naive.weight_count = design->weight_count;
  naive.lonely_psu = DATAMUNGE_STATS_LONELY_PSU_FAIL, naive.confidence = design->confidence;
  deff = (double*)datamunge_alloc(2 * k * sizeof(double));
  pos = (double*)datamunge_alloc(k * sizeof(double));
  owned = (char**)datamunge_alloc(k * sizeof(char*));
  lab = (datamunge_text*)datamunge_alloc(k * sizeof(datamunge_text));
  if (!deff || !pos || !owned || !lab) {
    datamunge_free(deff), datamunge_free(pos), datamunge_free(owned), datamunge_free(lab);
    return no_memory(who);
  }
  tmp = deff + k;
  memset(owned, 0, k * sizeof(char*));
  for (d = 0; d < k; ++d) {
    datamunge_stats_SurveyEstimate e, s;
    size_t n = 0, i;
    double row;
    if (domain_sizes[d] != ny) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: domain membership has the wrong length");
      goto done;
    }
    for (i = 0; i < domain_sizes[d]; ++i) n += domains[d][i] ? 1 : 0;
    if (n == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survey_domains: empty domain");
      goto done;
    }
    TRY_GOTO(datamunge_stats_survey_mean(design, y, ny, domains[d], domain_sizes[d], &e));
    TRY_GOTO(datamunge_stats_survey_mean(&naive, y, ny, domains[d], domain_sizes[d], &s));
    row = (double)(k - d);
    TRY_GOTO(seg1(p, e.lower, row + 0.1, e.upper, row + 0.1, kBlue, 2.6));
    TRY_GOTO(pt1(p, e.estimate, row + 0.1, kBlue, 6));
    TRY_GOTO(seg1(p, s.lower, row - 0.15, s.upper, row - 0.15, kGrey, 2.0));
    TRY_GOTO(pt1(p, s.estimate, row - 0.15, kGrey, 4));
    if (n_truth) {
      TRY_GOTO(seg1(p, truth[d], row - 0.32, truth[d], row + 0.32, kRed, 2.0));
      lo = truth[d] < lo ? truth[d] : lo;
      hi = hi < truth[d] ? truth[d] : hi;
    }
    if (s.standard_error > 0) deff[nd++] = pow(e.standard_error / s.standard_error, 2);
    lo = e.lower < lo ? e.lower : lo;
    lo = s.lower < lo ? s.lower : lo;
    hi = hi < e.upper ? e.upper : hi;
    hi = hi < s.upper ? s.upper : hi;
    datamunge_text_append(&t, names[d]);
    datamunge_text_appendf(&t, " (n = %zu)", n);
    if (t.failed) {
      st = no_memory(who);
      goto done;
    }
    /* Inserted at the front: the tick lists run bottom-up. */
    memmove(pos + 1, pos, d * sizeof(double));
    memmove(lab + 1, lab, d * sizeof(datamunge_text));
    memmove(owned + 1, owned, d * sizeof(char*));
    pos[0] = row;
    lab[0] = datamunge_text_n(t.data, t.size);
    owned[0] = t.data;
    t.data = NULL, t.size = 0, t.capacity = 0;
    if (longest < lab[0].size) longest = lab[0].size;
  }
  merge_sort(deff, tmp, nd);
  med = nd == 0 ? NAN : nd % 2 ? deff[nd / 2] : (deff[nd / 2 - 1] + deff[nd / 2]) / 2;
  pad = 0.06 * (hi - lo);
  TRY_GOTO(datamunge_plot_y_ticks(p, pos, k, lab, k));
  {
    const double left = 6.5 * (double)longest + 30.0;
    TRY_GOTO(datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), 110.0 < left ? left : 110.0, 24, 72,
                                                     72));
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Domain estimates")));
  datamunge_text_appendf(&t, "blue: design-based %.0f%% CI; grey: as independent draws%s; median design effect %.2f",
                         100 * design->confidence, n_truth == 0 ? "" : "; red: population value", med);
  if (t.failed) {
    st = no_memory(who);
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(t.data, t.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label.size ? x_label : datamunge_text_of("Weighted mean")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - pad, hi + pad));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.4, (double)k + 0.6));
  st = DATAMUNGE_OK;
done:
  for (d = 0; d < k; ++d) datamunge_free(owned[d]);
  datamunge_free(owned);
  datamunge_free(lab);
  datamunge_free(pos);
  datamunge_free(deff);
  datamunge_text_buffer_free(&t);
  return st;
}

static double kish(const double* w, size_t n) {
  double s = 0, s2 = 0;
  size_t i;
  for (i = 0; i < n; ++i) s += w[i], s2 += w[i] * w[i];
  return s * s / s2;
}

/** The g range widened to the finite bounds, and its padding. */
static void g_range(const double* g, size_t n, double lower, double upper, double* gmin, double* gmax, double* lo,
                    double* hi, double* pad) {
  size_t i;
  double span;
  *gmin = g[0], *gmax = g[0];
  for (i = 1; i < n; ++i) {
    if (g[i] < *gmin) *gmin = g[i];
    if (*gmax < g[i]) *gmax = g[i];
  }
  *lo = *gmin, *hi = *gmax;
  if (isfinite(lower)) *lo = lower < *lo ? lower : *lo;
  if (isfinite(upper)) *hi = *hi < upper ? upper : *hi;
  span = *hi - *lo;
  *pad = 0.05 * (span < 0.1 ? 0.1 : span);
}

datamunge_status datamunge_stats_plot_calibration_factors(datamunge_plot_PlotBuilder* h, const double* base_weights,
                                                         size_t n, const double* g, size_t ng, const double* weights,
                                                         size_t nw, double lower, double upper, size_t n_covariate) {
  static const datamunge_plot_RGB bar = {37, 99, 235, 0.6};
  enum { bins = 30 };
  double gmin, gmax, lo, hi, pad, width, count[bins];
  datamunge_text_buffer t = {0};
  size_t i, b;
  datamunge_status st;
  (void)base_weights;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_calibration_weights: no units");
  if (ng != n || nw != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_calibration_weights: result is for a different number of units");
  if (n_covariate != 0 && n_covariate != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_calibration_weights: one covariate value per unit");
  g_range(g, n, lower, upper, &gmin, &gmax, &lo, &hi, &pad);
  {
    const double span = gmax - gmin;
    width = (span < 1e-9 ? 1e-9 : span) / (double)bins;
  }
  for (b = 0; b < bins; ++b) count[b] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t k = (size_t)((g[i] - gmin) / width);
    count[bins - 1 < k ? bins - 1 : k] += 1;
  }
  for (b = 0; b < bins; ++b)
    if (count[b] > 0) {
      const double a = gmin + width * (double)b, e = a + width;
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, count[b], count[b]};
      DATAMUNGE_TRY(datamunge_plot_polygon(h, px, 4, py, 4, bar, true));
    }
  DATAMUNGE_TRY(datamunge_plot_abline_v(h, 1.0, kInk, 1.2));
  if (isfinite(lower)) DATAMUNGE_TRY(datamunge_plot_abline_v(h, lower, kRed, 1.6));
  if (isfinite(upper)) DATAMUNGE_TRY(datamunge_plot_abline_v(h, upper, kRed, 1.6));
  DATAMUNGE_TRY(datamunge_plot_set_text(h, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Calibration factors")));
  datamunge_text_appendf(&t, "g from %.2g to %.2g; effective n %.1f \xe2\x86\x92 %.1f", gmin, gmax,
                         kish(base_weights, n), kish(weights, n));
  if (t.failed) {
    st = no_memory("plot_calibration_weights");
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(t.data, t.size)));
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_X_LABEL,
                                   datamunge_text_of(isfinite(lower) || isfinite(upper)
                                                         ? "g = calibrated / design weight (red: bounds)"
                                                         : "g = calibrated / design weight")));
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Units")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(h), lo - pad, hi + pad));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  return st;
}

datamunge_status datamunge_stats_plot_calibration_scatter(datamunge_plot_PlotBuilder* s, const double* g,
                                                         const double* covariate, size_t n, double lower, double upper,
                                                         datamunge_text covariate_name) {
  static const datamunge_plot_RGB dot = {37, 99, 235, 0.45};
  const datamunge_text empty = {"", 0};
  double gmin, gmax, lo, hi, pad;
  datamunge_text_buffer t = {0};
  datamunge_status st;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_calibration_weights: no units");
  g_range(g, n, lower, upper, &gmin, &gmax, &lo, &hi, &pad);
  DATAMUNGE_TRY(datamunge_plot_points(s, covariate, n, g, n, empty, dot, 3.5));
  DATAMUNGE_TRY(datamunge_plot_abline(s, 1.0, 0.0, kInk, 1.0));
  if (isfinite(lower)) DATAMUNGE_TRY(datamunge_plot_abline(s, lower, 0.0, kRed, 1.4));
  if (isfinite(upper)) DATAMUNGE_TRY(datamunge_plot_abline(s, upper, 0.0, kRed, 1.4));
  datamunge_text_append(&t, datamunge_text_of("Factor against "));
  datamunge_text_append(&t, covariate_name.size ? covariate_name : datamunge_text_of("covariate"));
  if (t.failed) {
    st = no_memory("plot_calibration_weights");
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(s, DATAMUNGE_PLOT_TITLE, datamunge_text_n(t.data, t.size)));
  TRY_GOTO(datamunge_plot_set_text(s, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of("each point is a respondent")));
  TRY_GOTO(datamunge_plot_set_text(s, DATAMUNGE_PLOT_X_LABEL,
                                   covariate_name.size ? covariate_name : datamunge_text_of("Covariate")));
  TRY_GOTO(datamunge_plot_set_text(s, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("g")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(s), lo - pad, hi + pad));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  return st;
}
