/** @file heterogeneity_plots.c
 *  @brief Native conditional-treatment-effect and subgroup plot panels. */
#include <datamunge/causal/heterogeneity_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <fenv.h>
#include <math.h>
#include <stdlib.h>

/** @brief Fitted effect and its input row, used to obtain a stable rank. */
typedef struct EffectRank {
  double value; /**< Fitted CATE. */
  size_t row;   /**< Original unit index. */
} EffectRank;

/** @brief Color of the fitted CATE and subgroup intervals. */
static const datamunge_plot_RGB blue = {37, 99, 235, 1};
/** @brief Color of the zero reference and subgroup centers. */
static const datamunge_plot_RGB ink = {17, 24, 39, 1};
/** @brief Color of the ATE reference. */
static const datamunge_plot_RGB grey = {107, 114, 128, 1};

/** @brief Reports allocation failure while preparing a panel. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_heterogeneous_effects: out of memory");
}

/** @brief Compares fitted effects and retains input order on ties. */
static int compare_rank(const void* lhs, const void* rhs) {
  const EffectRank* a = lhs;
  const EffectRank* b = rhs;
  const bool nan_a = isnan(a->value), nan_b = isnan(b->value);
  if (nan_a != nan_b) return nan_a ? 1 : -1;
  if (a->value < b->value) return -1;
  if (b->value < a->value) return 1;
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Applies four standard panel labels in their plot-builder order. */
static datamunge_status panel_text(datamunge_plot_PlotBuilder* panel, const char* title,
    datamunge_text subtitle, const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(panel, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(panel, DATAMUNGE_PLOT_SUBTITLE, subtitle));
  DATAMUNGE_TRY(datamunge_plot_set_text(panel, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(panel, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Draws the ATE as at most twenty alternating segments across the rank axis. */
static datamunge_status dashed_ate(datamunge_plot_PlotBuilder* panel, size_t n, double ate) {
  double x0[21], x1[21], y[21];
  size_t k = 0;
  const double end = (double)n, step = end / 40.0;
  for (double x = 1.0; x < end; x += 2 * step) {
    x0[k] = x;
    x1[k] = x + step < end ? x + step : end;
    y[k++] = ate;
  }
  return datamunge_plot_segments(panel, x0, k, y, k, x1, k, y, k, grey, 1.2);
}

/** @brief Formats the subtitle with the previous rounding for the displayed ATE. */
static int cate_subtitle(char* buffer, size_t cap, size_t above, size_t n, size_t below, double ate) {
#ifdef FE_TONEAREST
  const int rounding = fegetround();
  const bool changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
#endif
  const int len = datamunge_text_snprintf(buffer, cap, "interval above 0: %zu of %zu; below 0: %zu; dashed: ATE %.3g",
                                           above, n, below, ate);
#ifdef FE_TONEAREST
  if (changed) fesetround(rounding);
#endif
  return len;
}

/** @brief Draws the sorted data and adjusts the panel's limits to include zero and truth. */
static datamunge_status draw_cate(datamunge_plot_PlotBuilder* panel, const double* rank, const double* fitted,
                                  const double* low, const double* high, const double* truth, size_t n, double ate) {
  DATAMUNGE_TRY(datamunge_plot_ribbon(panel, rank, n, low, n, high, n, (datamunge_plot_RGB){37, 99, 235, 0.18}));
  DATAMUNGE_TRY(datamunge_plot_abline(panel, 0, 0, ink, 1));
  DATAMUNGE_TRY(dashed_ate(panel, n, ate));
  if (truth)
    DATAMUNGE_TRY(datamunge_plot_points(panel, rank, n, truth, n, datamunge_text_of("true effect"),
        (datamunge_plot_RGB){220, 38, 38, 0.5}, 2.5));
  DATAMUNGE_TRY(datamunge_plot_line(panel, rank, n, fitted, n, datamunge_text_of("fitted CATE"), blue, 2.2));

  size_t above = 0, below = 0;
  double ylo = 0, yhi = 0;
  for (size_t i = 0; i < n; ++i) {
    above += low[i] > 0;
    below += high[i] < 0;
    if (low[i] < ylo) ylo = low[i];
    if (high[i] > yhi) yhi = high[i];
  }
  if (truth)
    for (size_t i = 0; i < n; ++i) {
      if (truth[i] < ylo) ylo = truth[i];
      if (truth[i] > yhi) yhi = truth[i];
    }
  char subtitle[192];
  const int len = cate_subtitle(subtitle, sizeof(subtitle), above, n, below, ate);
  if (len < 0 || (size_t)len >= sizeof(subtitle)) return no_memory();
  DATAMUNGE_TRY(panel_text(panel, "Conditional effects, sorted", datamunge_text_n(subtitle, (size_t)len),
                           "Unit rank by fitted effect", "Treatment effect"));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(panel);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 1, (double)n));
  return datamunge_plot_PlotSettings_set_y_limits(settings, ylo - 0.05 * (yhi - ylo), yhi + 0.25 * (yhi - ylo));
}

/** @brief Reorders all unit vectors using the ranks of the fitted effects. */
static datamunge_status cate_panel(datamunge_plot_PlotBuilder* panel, datamunge_cvec_f64 estimate,
                                  datamunge_cvec_f64 lower, datamunge_cvec_f64 upper, datamunge_cvec_f64 truth,
                                  double ate) {
  const size_t n = estimate.size;
  EffectRank* order = datamunge_calloc(n, sizeof(*order));
  double* workspace = datamunge_calloc(n, (truth.size ? 5 : 4) * sizeof(double));
  if (!order || !workspace) {
    datamunge_free(order);
    datamunge_free(workspace);
    return no_memory();
  }
  double* rank = workspace;
  double* est = rank + n;
  double* lo = est + n;
  double* hi = lo + n;
  double* tr = truth.size ? hi + n : NULL;
  for (size_t i = 0; i < n; ++i) order[i] = (EffectRank){datamunge_cvec_f64_get(estimate, i), i};
  qsort(order, n, sizeof(*order), compare_rank);
  for (size_t i = 0; i < n; ++i) {
    const size_t j = order[i].row;
    rank[i] = (double)(i + 1);
    est[i] = order[i].value;
    lo[i] = datamunge_cvec_f64_get(lower, j);
    hi[i] = datamunge_cvec_f64_get(upper, j);
    if (tr) tr[i] = datamunge_cvec_f64_get(truth, j);
  }
  const datamunge_status status = draw_cate(panel, rank, est, lo, hi, tr, n, ate);
  datamunge_free(workspace);
  datamunge_free(order);
  return status;
}

/** @brief Draws the forest intervals, center markers, and subgroup labels. */
static datamunge_status draw_forest(datamunge_plot_PlotBuilder* panel, const double* y, const double* estimate,
                                    const double* lo, const double* hi, const datamunge_text* labels,
                                    size_t n, double ate) {
  DATAMUNGE_TRY(datamunge_plot_abline_v(panel, 0, ink, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(panel, ate, grey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_segments(panel, lo, n, y, n, hi, n, y, n, blue, 2.2));
  DATAMUNGE_TRY(datamunge_plot_points(panel, estimate, n, y, n, datamunge_text_of(NULL), ink, 6));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(panel, labels, n));

  double xlo = ate < 0.0 ? ate : 0.0, xhi = ate > 0.0 ? ate : 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (lo[i] < xlo) xlo = lo[i];
    if (hi[i] > xhi) xhi = hi[i];
  }
  DATAMUNGE_TRY(panel_text(panel, "Subgroup effects",
      datamunge_text_of("estimates with confidence intervals; grey line: ATE"),
      "Average treatment effect in subgroup", ""));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(panel);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, xlo - 0.08 * (xhi - xlo), xhi + 0.08 * (xhi - xlo)));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -0.6, (double)n - 0.4);
}

/** @brief Prepares reversed subgroup tick labels and passes them to the forest builder. */
static datamunge_status forest_panel(datamunge_plot_PlotBuilder* panel, const datamunge_causal_SubgroupEffect* groups,
                                     size_t n, double ate) {
  double* workspace = datamunge_calloc(n, 4 * sizeof(double));
  datamunge_text* labels = datamunge_calloc(n, sizeof(*labels));
  if (!workspace || !labels) {
    datamunge_free(workspace);
    datamunge_free(labels);
    return no_memory();
  }
  double* y = workspace, *est = y + n, *lo = est + n, *hi = lo + n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    const datamunge_causal_SubgroupEffect* g = &groups[i];
    if (g->group.size && !g->group.data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_heterogeneous_effects: invalid subgroup label");
      break;
    }
    const size_t tick = n - 1 - i;
    y[i] = (double)tick;
    est[i] = g->estimate;
    lo[i] = g->lower;
    hi[i] = g->upper;
    datamunge_text_buffer text = {0};
    datamunge_text_append(&text, g->group);
    datamunge_text_appendf(&text, " (n = %zu)", g->size);
    const size_t len = text.size;
    char* label = NULL;
    status = datamunge_text_take(&text, &label);
    labels[tick] = datamunge_text_n(label, len);
  }
  if (status == DATAMUNGE_OK) status = draw_forest(panel, y, est, lo, hi, labels, n, ate);
  for (size_t i = 0; i < n; ++i) datamunge_free((void*)labels[i].data);
  datamunge_free(labels);
  datamunge_free(workspace);
  return status;
}

datamunge_status datamunge_causal_plot_heterogeneous_effects(datamunge_plot_PlotBuilder* effects_panel,
    datamunge_plot_PlotBuilder* subgroups_panel, datamunge_cvec_f64 estimate, datamunge_cvec_f64 lower,
    datamunge_cvec_f64 upper, const datamunge_causal_SubgroupEffect* subgroups, size_t n_subgroups,
    double ate, datamunge_cvec_f64 truth) {
  if (!estimate.size || lower.size != estimate.size || upper.size != estimate.size ||
      !estimate.data || !lower.data || !upper.data || !effects_panel)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_heterogeneous_effects: need per-unit effects and limits");
  if (truth.size && (truth.size != estimate.size || !truth.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_heterogeneous_effects: one true effect per unit");
  if (n_subgroups && (!subgroups || !subgroups_panel))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_heterogeneous_effects: missing subgroup data or panel");
  DATAMUNGE_TRY(cate_panel(effects_panel, estimate, lower, upper, truth, ate));
  return n_subgroups ? forest_panel(subgroups_panel, subgroups, n_subgroups, ate) : DATAMUNGE_OK;
}
