/** @file survival_plots.c
 *  @brief Native survival, cumulative-hazard, Cox, RMST and Turnbull panels.
 */
#include <datamunge/stats/survival_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/interval_layers.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/lowess.h>
#include <datamunge/stats/nelson_aalen.h>
#include <datamunge/stats/rmst.h>
#include <datamunge/stats/survival_accuracy.h>
#include <datamunge/stats/survival_tests.h>

#include "detail/model_plot_helpers.h"

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Text colour for the risk table. */
static const datamunge_plot_RGB grey = {107, 114, 128, 1};
/** @brief Muted colour for the rule above the risk table. */
static const datamunge_plot_RGB light = {156, 163, 175, .8};

/** @brief Returns the shared allocation error for survival figures. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "survival plots: out of memory");
}

/** @brief Allocates scratch space with checked multiplication. */
static void* allocate(size_t count, size_t bytes) {
  return count > SIZE_MAX / bytes ? NULL : datamunge_alloc(count * bytes);
}

/** @brief Applies opacity while retaining the palette colour. */
static datamunge_plot_RGB transparent(datamunge_plot_RGB color, double alpha) {
  color.alpha = alpha;
  return color;
}

/** @brief A sorted group label and an input row used to break ties. */
typedef struct GroupIndex {
  int label;  /**< Display group. */
  size_t row; /**< Input order. */
} GroupIndex;

/** @brief One slice of the grouped observations. */
typedef struct Group {
  int label;    /**< Display group. */
  size_t begin; /**< Offset into the grouped rows. */
  size_t count; /**< Number of rows. */
} Group;

/** @brief Grouped records, kept in original row order within each group. */
typedef struct GroupedSample {
  datamunge_stats_SurvivalObservation* ordered;     /**< Optional owned, grouped rows. */
  const datamunge_stats_SurvivalObservation* data;  /**< Grouped rows, or original rows for one implicit group. */
  Group* groups;                                   /**< Group slices in increasing label order. */
  size_t count;                                    /**< Number of distinct groups. */
} GroupedSample;

/** @brief Orders by group label and then by input row. */
static int compare_group(const void* a, const void* b) {
  const GroupIndex* x = a;
  const GroupIndex* y = b;
  if (x->label != y->label) return (x->label > y->label) - (x->label < y->label);
  return (x->row > y->row) - (x->row < y->row);
}

/** @brief Partitions compact labels by counting them, without sorting all observations. */
static datamunge_status group_compact_labels(const datamunge_stats_SurvivalPlotSample* sample, int first,
    size_t labels, GroupedSample* out) {
  size_t* offsets = datamunge_calloc(labels, sizeof(*offsets));
  if (!offsets) return no_memory();
  for (size_t i = 0; i < sample->count; ++i)
    ++offsets[(unsigned int)sample->groups[i] - (unsigned int)first];
  for (size_t i = 0, begin = 0; i < labels; ++i) {
    const size_t count = offsets[i];
    if (!count) continue;
    out->groups[out->count++] = (Group){first + (int)i, begin, count};
    offsets[i] = begin;
    begin += count;
  }
  for (size_t i = 0; i < sample->count; ++i) {
    const size_t slot = (unsigned int)sample->groups[i] - (unsigned int)first;
    out->ordered[offsets[slot]++] = sample->observations[i];
  }
  datamunge_free(offsets);
  return DATAMUNGE_OK;
}

/** @brief Partitions the sample while retaining the observation order for tied-time estimates. */
static datamunge_status group_sample(const datamunge_stats_SurvivalPlotSample* sample, const char* who,
    GroupedSample* out) {
  if (sample->group_count && (sample->group_count != sample->count || !sample->groups))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one group per observation", who);
  const size_t count = sample->count;
  out->groups = allocate(sample->group_count ? count : 1, sizeof(*out->groups));
  if (!out->groups) return no_memory();
  if (!sample->group_count) {
    out->groups[0] = (Group){0, 0, count};
    out->data = sample->observations;
    out->count = 1;
    return DATAMUNGE_OK;
  }
  out->ordered = allocate(count, sizeof(*out->ordered));
  if (!out->ordered) return no_memory();
  out->data = out->ordered;
  int first = sample->groups[0], last = first;
  for (size_t i = 1; i < count; ++i) {
    if (first > sample->groups[i]) first = sample->groups[i];
    if (last < sample->groups[i]) last = sample->groups[i];
  }
  const unsigned int span = (unsigned int)last - (unsigned int)first;
  if (span < count && span <= INT_MAX) return group_compact_labels(sample, first, (size_t)span + 1, out);
  GroupIndex* index = allocate(count, sizeof(*index));
  if (!index) return no_memory();
  for (size_t i = 0; i < count; ++i) index[i] = (GroupIndex){sample->groups[i], i};
  qsort(index, count, sizeof(*index), compare_group);
  for (size_t i = 0; i < count; ++i) {
    if (!i || index[i].label != index[i - 1].label)
      out->groups[out->count++] = (Group){index[i].label, i, 0};
    ++out->groups[out->count - 1].count;
    out->ordered[i] = sample->observations[index[i].row];
  }
  datamunge_free(index);
  return DATAMUNGE_OK;
}

/** @brief Borrows a supplied group name or formats its automatic name. */
static datamunge_status plot_group_label(const datamunge_text* names, size_t count,
    const Group* groups, size_t group_count, size_t index, const char* who, char* buffer, size_t capacity,
    datamunge_text* out) {
  if (count && (count != group_count || !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one label per group", who);
  if (count) *out = names[index];
  else if (group_count == 1) *out = datamunge_text_of("All");
  else {
    datamunge_text_snprintf(buffer, capacity, "Group %d", groups[index].label);
    *out = datamunge_text_of(buffer);
  }
  return DATAMUNGE_OK;
}

/** @brief Finds the largest follow-up time, with unit extent for an all-zero sample. */
static double max_time(const datamunge_stats_SurvivalPlotSample* sample) {
  double time = 0;
  for (size_t i = 0; i < sample->count; ++i)
    if (time < sample->observations[i].time) time = sample->observations[i].time;
  return time > 0 ? time : 1;
}

/** @brief Writes right-continuous step coordinates into arrays of at least 2n + 2 elements. */
static size_t step_coordinates(const double* t, const double* v, size_t n, bool extend, double start,
    double end, double origin, double* x, double* y) {
  size_t used = 1;
  x[0] = extend ? origin : t[0];
  y[0] = extend ? start : v[0];
  for (size_t i = extend ? 0 : 1; i < n; ++i) {
    if (extend && t[i] > end) break;
    x[used] = x[used + 1] = t[i];
    y[used] = y[used - 1];
    y[used + 1] = v[i];
    used += 2;
  }
  if (extend) {
    x[used] = end;
    y[used] = y[used - 1];
    ++used;
  }
  return used;
}

/** @brief Adds a right-continuous curve with optional initial and final segments. */
static datamunge_status step_line(datamunge_plot_PlotBuilder* plot, const double* t, const double* v, size_t n,
    bool extend, double start, double end, datamunge_text name, datamunge_plot_RGB color) {
  if (n > SIZE_MAX / 4 - 1) return no_memory();
  const size_t capacity = 2 * n + 2;
  double* x = allocate(capacity, 2 * sizeof(double));
  if (!x) return no_memory();
  double* y = x + capacity;
  const size_t used = step_coordinates(t, v, n, extend, start, end, 0, x, y);
  const datamunge_status status = datamunge_plot_line(plot, x, used, y, used, name, color, 2);
  datamunge_free(x);
  return status;
}

/** @brief Extends the last band step slightly when it ends at the displayed time limit. */
static datamunge_status step_ribbon(datamunge_plot_PlotBuilder* plot, const double* x, const double* lower,
    const double* upper, size_t n, double tmax, datamunge_plot_RGB color) {
  const double last = x[n - 1], extent = fabs(last);
  const double end = tmax > last ? tmax : last + 1e-9 * (extent > 1 ? extent : 1);
  return datamunge_plot_add_step_ribbon(plot, datamunge_cvec_f64_of(x, n), datamunge_cvec_f64_of(lower, n),
      datamunge_cvec_f64_of(upper, n), end, color);
}

/** @brief Counts the records still at risk at a table time from the ordered Kaplan–Meier points. */
static size_t risk_count(const datamunge_stats_KaplanMeierEstimate* km, double time) {
  if (isnan(time)) return 0;
  size_t lo = 0, hi = km->n_points;
  while (lo < hi) {
    const size_t middle = lo + (hi - lo) / 2;
    if (km->points[middle].time < time) lo = middle + 1;
    else hi = middle;
  }
  return lo == km->n_points ? 0 : km->points[lo].at_risk;
}

/** @brief Draws one Kaplan–Meier curve, its uncertainty and its risk-table row. */
static datamunge_status km_panel(datamunge_plot_PlotBuilder* plot, const datamunge_stats_KaplanMeierEstimate* km,
    const datamunge_stats_SurvivalPlotSample* sample, const GroupedSample* groups, size_t index,
    double tmax, double z, bool medians, datamunge_cvec_f64 times, double row_y) {
  const size_t n = km->n_points;
  if (n == SIZE_MAX) return no_memory();
  double* scratch = allocate(n + 1, 4 * sizeof(double));
  if (!scratch) return no_memory();
  double* t = scratch;
  double* s = t + n + 1;
  double* lower = s + n + 1;
  double* upper = lower + n + 1;
  t[0] = 0;
  lower[0] = upper[0] = 1;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_KaplanMeierPoint* p = &km->points[i];
    t[i + 1] = p->time;
    s[i + 1] = p->survival;
    double lo = p->survival, hi = p->survival;
    if (z > 0 && p->survival > 0 && p->survival < 1 && p->standard_error > 0) {
      const double theta = z * p->standard_error / (p->survival * fabs(log(p->survival)));
      lo = pow(p->survival, exp(theta));
      hi = pow(p->survival, exp(-theta));
    }
    lower[i + 1] = lo;
    upper[i + 1] = hi;
  }
  const datamunge_plot_RGB color = datamunge_plot_class_color(index);
  char label_text[48];
  datamunge_text name = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (z > 0) status = step_ribbon(plot, t, lower, upper, n + 1, tmax, transparent(color, .15));
  if (status == DATAMUNGE_OK) status = plot_group_label(sample->labels, sample->label_count, groups->groups, groups->count, index, "plot_survival_curves",
                                                  label_text, sizeof(label_text), &name);
  if (status == DATAMUNGE_OK) status = step_line(plot, t + 1, s + 1, n, true, 1, tmax, name, color);

  size_t censored = 0;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    const datamunge_stats_KaplanMeierPoint* p = &km->points[i];
    if (!p->censored) continue;
    t[censored] = p->time;
    lower[censored] = p->survival - .018;
    upper[censored++] = p->survival + .018;
  }
  if (censored && status == DATAMUNGE_OK)
    status = datamunge_plot_segments(plot, t, censored, lower, censored, t, censored, upper, censored, color, 1.3);
  datamunge_free(scratch);
  if (status != DATAMUNGE_OK) return status;

  if (medians && km->has_median) {
    const double m = km->median_time;
    const double x0[] = {0, m}, y0[] = {.5, .5}, x1[] = {m, m}, y1[] = {.5, 0};
    DATAMUNGE_TRY(datamunge_plot_segments(plot, x0, 2, y0, 2, x1, 2, y1, 2, transparent(color, .7), 1));
  }
  for (size_t i = 0; i < times.size; ++i) {
    const double time = datamunge_cvec_f64_get(times, i);
    datamunge_text_snprintf(label_text, sizeof(label_text), "%zu", risk_count(km, time));
    DATAMUNGE_TRY(datamunge_plot_text(plot, time, row_y, datamunge_text_of(label_text), color, 11, .5));
  }
  return DATAMUNGE_OK;
}

/** @brief Formats the Kaplan–Meier annotation in the legacy display order. */
static datamunge_status km_subtitle(datamunge_plot_PlotBuilder* plot, const datamunge_stats_SurvivalPlotSample* sample,
    const datamunge_stats_SurvivalCurveOptions* options, size_t groups) {
  datamunge_stats_SurvivalGroupTest test = {0};
  const bool show_test = options->log_rank && groups > 1;
  if (show_test) DATAMUNGE_TRY(datamunge_stats_survival_group_test(sample->observations, sample->count,
                                sample->groups, sample->group_count, NULL, &test));
  const double percent = 100 * options->confidence;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_buffer text = {0};
  if (show_test) {
    datamunge_text_appendf(&text, "log-rank χ² = %.2f on %zu df, ", test.chi_square, test.degrees_of_freedom);
    if (test.p_value < 1e-4) datamunge_text_append(&text, datamunge_text_of("p < 0.0001; "));
    else datamunge_text_appendf(&text, "p = %.4f; ", test.p_value);
  }
  if (options->confidence > 0) datamunge_text_appendf(&text, "%.0f%% log–log bands; ", percent);
  datamunge_text_append(&text, datamunge_text_of("ticks mark censoring"));
  if (options->medians) datamunge_text_append(&text, datamunge_text_of("; lines mark medians"));
  if (restore) (void)fesetround(rounding);
  const datamunge_status status = text.failed ? no_memory() :
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, (datamunge_text){text.data, text.size});
  datamunge_stats_SurvivalGroupTest_clear(&test);
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Applies titles, limits and risk-time ticks after the estimate has been drawn. */
static datamunge_status km_axes(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 t, double tmax, size_t groups) {
  const double table_top = -.05, row = .075;
  const double first = datamunge_cvec_f64_get(t, 0), last = datamunge_cvec_f64_get(t, t.size - 1);
  const double limit = tmax < last ? last : tmax;
  const double y = table_top + .03;
  DATAMUNGE_TRY(datamunge_plot_segments(plot, &first, 1, &y, 1, &limit, 1, &y, 1, light, .8));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Survival")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Time")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Survival probability")));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, table_top - row * ((double)groups + .6),
                                                       1.06 + .07 * (double)groups));
  const double pos[] = {0, .25, .5, .75, 1};
  const datamunge_text labels[] = {{"0", 1}, {"0.25", 4}, {"0.5", 3}, {"0.75", 4}, {"1", 1}};
  DATAMUNGE_TRY(datamunge_plot_y_ticks(plot, pos, 5, labels, 5));
  double* x = allocate(t.size, sizeof(*x));
  datamunge_text* ticks = allocate(t.size, sizeof(*ticks));
  char (*text)[32] = allocate(t.size, sizeof(*text));
  datamunge_status status = DATAMUNGE_OK;
  if (!x || !ticks || !text) {
    status = no_memory();
  } else {
    const int rounding = fegetround();
    const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
    for (size_t i = 0; i < t.size; ++i) {
      x[i] = datamunge_cvec_f64_get(t, i);
      datamunge_text_snprintf(text[i], sizeof(text[i]), "%.3g", x[i]);
      ticks[i] = datamunge_text_of(text[i]);
    }
    if (restore) (void)fesetround(rounding);
    status = datamunge_plot_x_ticks(plot, x, t.size, ticks, t.size);
  }
  datamunge_free(x);
  datamunge_free(ticks);
  datamunge_free(text);
  if (status != DATAMUNGE_OK) return status;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, (first < 0 ? first : 0) - .04 * tmax, 1.04 * limit));
  datamunge_plot_PlotSettings_set_size(settings, 760, 520 + 26 * groups);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_survival_curves(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalPlotSample* sample, const datamunge_stats_SurvivalCurveOptions* options) {
  if (!sample || !sample->count || !sample->observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_curves: no observations");
  const datamunge_stats_SurvivalCurveOptions defaults = {.confidence = .95, .medians = true, .log_rank = true};
  if (!options) options = &defaults;
  if (options->confidence < 0 || options->confidence >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_curves: confidence must be in [0, 1)");
  GroupedSample groups = {0};
  datamunge_status status = group_sample(sample, "plot_survival_curves", &groups);
  if (status != DATAMUNGE_OK) goto done;
  const double tmax = max_time(sample);
  double automatic[5];
  datamunge_cvec_f64 times = options->risk_times;
  if (!times.size) {
    for (size_t i = 0; i < 5; ++i) automatic[i] = tmax * (double)i / 4;
    times = datamunge_cvec_f64_of(automatic, 5);
  }
  if (!times.data) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_curves: missing risk times");
    goto done;
  }
  double z = 0;
  if (options->confidence > 0) status = datamunge_random_normal_quantile_unit(.5 + options->confidence / 2, &z);
  if (status != DATAMUNGE_OK) goto done;
  const double table_top = -.05, row = .075;
  const double mid = .5 * (datamunge_cvec_f64_get(times, 0) + datamunge_cvec_f64_get(times, times.size - 1));
  status = datamunge_plot_text(plot, mid, table_top + .005, datamunge_text_of("Number at risk"), grey, 11, .5);
  for (size_t i = 0; i < groups.count && status == DATAMUNGE_OK; ++i) {
    const Group* group = &groups.groups[i];
    datamunge_stats_KaplanMeierEstimate estimate = {0};
    status = datamunge_stats_kaplan_meier(groups.data + group->begin, group->count, &estimate);
    if (status == DATAMUNGE_OK)
      status = km_panel(plot, &estimate, sample, &groups, i, tmax, z, options->medians, times,
                        table_top - row * (double)(i + 1));
    datamunge_stats_KaplanMeierEstimate_clear(&estimate);
  }
  if (status == DATAMUNGE_OK) status = km_subtitle(plot, sample, options, groups.count);
  if (status == DATAMUNGE_OK) status = km_axes(plot, times, tmax, groups.count);
done:
  datamunge_free(groups.ordered);
  datamunge_free(groups.groups);
  return status;
}

/** @brief Adds one cumulative hazard and its log-time diagnostic for a native estimate. */
static datamunge_status hazard_panel(datamunge_plot_PlotBuilder* hazard, datamunge_plot_PlotBuilder* loglog,
    const datamunge_stats_SurvivalPlotSample* sample, const GroupedSample* groups, size_t index,
    const datamunge_stats_NelsonAalenPoint* estimate, size_t n, double tmax, double* hmax) {
  if (n == SIZE_MAX) return no_memory();
  const size_t capacity = n + 1;
  double* memory = allocate(capacity, 6 * sizeof(double));
  if (!memory) return no_memory();
  double* t = memory;
  double* h = t + capacity;
  double* lower = h + capacity;
  double* upper = lower + capacity;
  double* lt = upper + capacity;
  double* lh = lt + capacity;
  t[0] = h[0] = lower[0] = upper[0] = 0;
  double max_upper = 0;
  size_t n_log = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_NelsonAalenPoint* point = &estimate[i];
    const double value = point->cumulative_hazard;
    t[i + 1] = point->time;
    h[i + 1] = value;
    lower[i + 1] = value < point->lower ? value : point->lower;
    upper[i + 1] = point->upper < value ? value : point->upper;
    if (max_upper < upper[i + 1]) max_upper = upper[i + 1];
    if (point->time > 0 && value > 0 && point->events > 0) {
      lt[n_log] = log(point->time);
      lh[n_log++] = log(value);
    }
  }
  const datamunge_plot_RGB color = datamunge_plot_class_color(index);
  datamunge_status status = step_ribbon(hazard, t, lower, upper, capacity, tmax, transparent(color, .15));
  char label_text[48];
  datamunge_text label = {0};
  if (status == DATAMUNGE_OK) status = plot_group_label(sample->labels, sample->label_count, groups->groups, groups->count, index, "plot_cumulative_hazard",
                                                  label_text, sizeof(label_text), &label);
  if (status == DATAMUNGE_OK) status = step_line(hazard, t + 1, h + 1, n, true, 0, tmax, label, color);
  if (status == DATAMUNGE_OK && n_log >= 2) status = step_line(loglog, lt, lh, n_log, false, 0, 0, label, color);
  if (status == DATAMUNGE_OK && n_log != 0)
    status = datamunge_plot_points(loglog, lt, n_log, lh, n_log, (datamunge_text){0}, transparent(color, .8), 3);
  if (*hmax < max_upper) *hmax = max_upper;
  datamunge_free(memory);
  return status;
}

/** @brief Labels both hazard panels and scales the cumulative hazard. */
static datamunge_status label_hazards(datamunge_plot_PlotBuilder* hazard, datamunge_plot_PlotBuilder* loglog,
    double confidence, double hmax, size_t groups) {
  char label[64];
  const double percent = 100 * confidence;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(label, sizeof(label), "Nelson–Aalen with %.0f%% bands", percent);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(datamunge_plot_set_text(hazard, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Cumulative hazard")));
  DATAMUNGE_TRY(datamunge_plot_set_text(hazard, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(label)));
  DATAMUNGE_TRY(datamunge_plot_set_text(hazard, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Time")));
  DATAMUNGE_TRY(datamunge_plot_set_text(hazard, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("H(t)")));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(hazard), 0,
                                                        hmax * (1.08 + .08 * (double)groups)));
  const char* description = groups > 1 ?
      "parallel curves support proportional hazards; straight lines a Weibull model" :
      "a straight line supports a Weibull model (slope = shape)";
  DATAMUNGE_TRY(datamunge_plot_set_text(loglog, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Log cumulative hazard")));
  DATAMUNGE_TRY(datamunge_plot_set_text(loglog, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(description)));
  DATAMUNGE_TRY(datamunge_plot_set_text(loglog, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("log time")));
  return datamunge_plot_set_text(loglog, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("log H(t)"));
}

datamunge_status datamunge_stats_plot_cumulative_hazard(datamunge_plot_PlotBuilder* hazard,
    datamunge_plot_PlotBuilder* loglog, const datamunge_stats_SurvivalPlotSample* sample, double confidence) {
  if (!sample || !sample->count || !sample->observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cumulative_hazard: no observations");
  GroupedSample groups = {0};
  datamunge_status status = group_sample(sample, "plot_cumulative_hazard", &groups);
  double hmax = 0;
  const double tmax = max_time(sample);
  datamunge_stats_NelsonAalenOptions options = datamunge_stats_NelsonAalenOptions_init();
  options.confidence = confidence;
  for (size_t i = 0; i < groups.count && status == DATAMUNGE_OK; ++i) {
    const Group* group = &groups.groups[i];
    datamunge_stats_NelsonAalenPoint* points = allocate(group->count, sizeof(*points));
    if (!points) {
      status = no_memory();
      break;
    }
    size_t n = 0;
    status = datamunge_stats_nelson_aalen(groups.data + group->begin, group->count, &options, points, &n);
    if (status == DATAMUNGE_OK) status = hazard_panel(hazard, loglog, sample, &groups, i, points, n, tmax, &hmax);
    datamunge_free(points);
  }
  if (status == DATAMUNGE_OK) status = label_hazards(hazard, loglog, confidence, hmax, groups.count);
  datamunge_free(groups.ordered);
  datamunge_free(groups.groups);
  return status;
}

/** @brief Formats plot numbers like C++ std::format, independently of locale and rounding mode. */
static void display_format(char* buffer, size_t size, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

/** @brief Formats a label with nearest decimal rounding and restores the caller's mode. */
static void display_format(char* buffer, size_t size, const char* format, ...) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  va_list args;
  va_start(args, format);
  datamunge_text_vsnprintf(buffer, size, format, args);
  va_end(args);
  if (restore) (void)fesetround(rounding);
}

/** @brief Formats a p-value with the small-value cutoff used by the survival figures. */
static void display_p_value(double p, char* buffer, size_t size) {
  if (p < 1e-4) display_format(buffer, size, "p < 0.0001");
  else display_format(buffer, size, "p = %.4f", p);
}

/** @brief Applies a title, subtitle and both axis labels to a survival figure. */
static datamunge_status survival_titles(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    const char* subtitle, datamunge_text x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Draws ratio-scale ticks at 1, 2 and 5 per decade, or three evenly spaced log ticks. */
static datamunge_status ratio_axis(datamunge_plot_PlotBuilder* plot, double lo, double hi) {
  double at[21];
  datamunge_text text[21];
  char precise[3][384];
  size_t n = 0;
  const double factors[] = {1, 2, 5};
  const datamunge_text labels[7][3] = {
    {{"0.001", 5}, {"0.002", 5}, {"0.005", 5}},
    {{"0.01", 4}, {"0.02", 4}, {"0.05", 4}},
    {{"0.1", 3}, {"0.2", 3}, {"0.5", 3}},
    {{"1", 1}, {"2", 1}, {"5", 1}},
    {{"10", 2}, {"20", 2}, {"50", 2}},
    {{"100", 3}, {"200", 3}, {"500", 3}},
    {{"1000", 4}, {"2000", 4}, {"5000", 4}}
  };
  for (int e = -3; e <= 3; ++e) {
    const double decade = pow(10, (double)e);
    for (size_t i = 0; i < 3; ++i) {
      const double position = log(factors[i] * decade);
      if (position >= lo - 1e-12 && position <= hi + 1e-12) {
        at[n] = position;
        text[n] = labels[e + 3][i];
        ++n;
      }
    }
  }
  if (n < 2) {
    at[0] = lo;
    at[1] = .5 * (lo + hi);
    at[2] = hi;
    n = 3;
    for (size_t i = 0; i < n; ++i) {
      display_format(precise[i], sizeof precise[i], "%.2f", exp(at[i]));
      text[i] = datamunge_text_of(precise[i]);
    }
  }
  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, at, n, text, n));
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), lo, hi);
}

datamunge_status datamunge_stats_plot_hazard_ratios(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 standard_errors, const datamunge_text* names, size_t count,
    double level) {
  const size_t n = coefficients.size;
  if (!n || !coefficients.data || standard_errors.size != n || !standard_errors.data || count != n || !names)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hazard_ratios: one standard error and one name per coefficient");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hazard_ratios: level must be in (0, 1)");
  for (size_t i = 0; i < n; ++i) {
    if (!(datamunge_cvec_f64_get(standard_errors, i) >= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hazard_ratios: negative standard error");
    if (names[i].size && !names[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hazard_ratios: missing label text");
  }
  double z;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(.5 + level / 2, 0, 1, &z));
  double* bounds = allocate(n, 2 * sizeof(double));
  datamunge_text* labels = datamunge_calloc(n, sizeof(*labels));
  datamunge_plot_RGB* colors = allocate(n, sizeof(*colors));
  datamunge_status status = DATAMUNGE_OK;
  if (!bounds || !labels || !colors) {
    status = no_memory();
    goto done;
  }
  double* lo = bounds;
  double* hi = bounds + n;
  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, blue = DATAMUNGE_STATS_PLOT_BLUE;
  for (size_t i = 0; i < n; ++i) {
    const double beta = datamunge_cvec_f64_get(coefficients, i);
    const double se = datamunge_cvec_f64_get(standard_errors, i);
    lo[i] = beta - z * se;
    hi[i] = beta + z * se;
    char tail[1024];
    display_format(tail, sizeof tail, "  %.2f (%.2f, %.2f)", exp(beta), exp(lo[i]), exp(hi[i]));
    const size_t tail_size = strlen(tail);
    char* label = names[i].size <= SIZE_MAX - tail_size ? datamunge_alloc(names[i].size + tail_size) : NULL;
    if (!label) {
      status = no_memory();
      goto done;
    }
    if (names[i].size) memcpy(label, names[i].data, names[i].size);
    memcpy(label + names[i].size, tail, tail_size);
    labels[i] = (datamunge_text){label, names[i].size + tail_size};
    colors[i] = lo[i] > 0 ? red : hi[i] < 0 ? blue : grey;
  }
  const datamunge_plot_IntervalPlotOptions options = {
      .labels = labels, .label_count = n, .reference = 0, .color = grey, .point_colors = colors, .point_color_count = n};
  status = datamunge_plot_interval_plot(plot, coefficients, datamunge_cvec_f64_of(lo, n),
      datamunge_cvec_f64_of(hi, n), &options);
  if (status != DATAMUNGE_OK) goto done;
  double a = lo[0], b = hi[0];
  for (size_t i = 1; i < n; ++i) {
    if (lo[i] < a) a = lo[i];
    if (hi[i] > b) b = hi[i];
  }
  a = a < 0 ? a : 0;
  b = b > 0 ? b : 0;
  const double pad = .08 * (b - a < .1 ? .1 : b - a);
  status = ratio_axis(plot, a - pad, b + pad);
  if (status != DATAMUNGE_OK) goto done;
  char subtitle[128];
  display_format(subtitle, sizeof subtitle, "%.0f%% Wald intervals on a log scale; red: interval above 1, blue: below 1",
      100 * level);
  status = survival_titles(plot, datamunge_text_of("Hazard ratios"), subtitle,
      datamunge_text_of("Hazard ratio (log scale)"), "");
  if (status == DATAMUNGE_OK) status = datamunge_stats_detail_fit_row_labels(plot, labels, n, true);
  if (status == DATAMUNGE_OK) {
    const size_t height = 140 + 44 * n;
    datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(plot), 860, height < 320 ? 320 : height);
  }
done:
  if (labels)
    for (size_t i = 0; i < n; ++i) datamunge_free((void*)labels[i].data);
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_free(bounds);
  return status;
}

/** @brief Draws the robust LOWESS fit over a diagnostic scatter layer. */
static datamunge_status diagnostic_smooth(datamunge_plot_PlotBuilder* plot, const double* x, const double* y,
    size_t n, bool martingale) {
  if (n < 4) return DATAMUNGE_OK;
  double* fit = allocate(n, 2 * sizeof(double));
  if (!fit) return no_memory();
  datamunge_status status = datamunge_stats_lowess(x, y, n, martingale ? .4 : 2.0 / 3.0, 3, -1, fit, fit + n);
  if (status == DATAMUNGE_OK) {
    if (martingale)
      for (size_t i = 0; i < n; ++i)
        if (fit[n + i] > 1) fit[n + i] = 1;
    const datamunge_plot_RGB color = martingale ? (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED :
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK;
    status = datamunge_plot_line(plot, fit, n, fit + n, n, datamunge_text_of(martingale ? "lowess" : "lowess β(t)"),
        color, 2);
  }
  datamunge_free(fit);
  return status;
}

datamunge_status datamunge_stats_plot_schoenfeld_panel(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 time, datamunge_cvec_f64 residual, double coefficient, double statistic, double p_value,
    datamunge_text name) {
  if (time.size != residual.size || (time.size && (!time.data || !residual.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_schoenfeld: test, fit and names do not match");
  const size_t n = time.size;
  double* points = n ? allocate(n, 2 * sizeof(double)) : NULL;
  if (n && !points) return no_memory();
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    const double r = datamunge_cvec_f64_get(residual, i);
    if (isfinite(r)) {
      points[used] = datamunge_cvec_f64_get(time, i);
      points[n + used++] = r;
    }
  }
  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, point = DATAMUNGE_STATS_PLOT_POINT;
  datamunge_status status = datamunge_plot_abline(plot, coefficient, 0, red, 1.2);
  if (status == DATAMUNGE_OK && used)
    status = datamunge_plot_points(plot, points, used, points + n, used, (datamunge_text){0}, point, 3);
  if (status == DATAMUNGE_OK && used >= 4) status = diagnostic_smooth(plot, points, points + n, used, false);
  datamunge_free(points);
  DATAMUNGE_TRY(status);
  char p[384], subtitle[1152];
  display_p_value(p_value, p, sizeof p);
  display_format(subtitle, sizeof subtitle, "red: β = %.3f; PH test χ² = %.2f, %s", coefficient, statistic, p);
  return survival_titles(plot, name, subtitle, datamunge_text_of("Transformed time g(t)"), "Scaled Schoenfeld residual");
}

datamunge_status datamunge_stats_plot_cox_martingale(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 covariate, datamunge_cvec_f64 residual, datamunge_text name) {
  const size_t n = covariate.size;
  if (residual.size != n || (n && (!covariate.data || !residual.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cox_residuals: one residual per covariate value");
  double* points = n ? allocate(n, 2 * sizeof(double)) : NULL;
  if (n && !points) return no_memory();
  double* y = n ? points + n : NULL;
  for (size_t i = 0; i < n; ++i) {
    points[i] = datamunge_cvec_f64_get(covariate, i);
    y[i] = datamunge_cvec_f64_get(residual, i);
  }
  datamunge_status status = datamunge_plot_abline(plot, 0, 0, light, 1);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, points, n, y, n, (datamunge_text){0},
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 3);
  if (status == DATAMUNGE_OK) status = diagnostic_smooth(plot, points, y, n, true);
  datamunge_free(points);
  DATAMUNGE_TRY(status);
  return survival_titles(plot, name, "martingale residuals; a curved smooth suggests a transformation",
      name, "Martingale residual");
}

datamunge_status datamunge_stats_plot_cox_deviance(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 residual) {
  const size_t n = residual.size;
  if (n && !residual.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cox_residuals: missing residual data");
  double* points = n ? allocate(n, 4 * sizeof(double)) : NULL;
  if (n && !points) return no_memory();
  double* y = n ? points + n : NULL;
  double* x_out = n ? points + 2 * n : NULL;
  double* y_out = n ? points + 3 * n : NULL;
  size_t outliers = 0;
  for (size_t i = 0; i < n; ++i) {
    points[i] = (double)(i + 1);
    y[i] = datamunge_cvec_f64_get(residual, i);
    if (fabs(y[i]) > 2.5) {
      x_out[outliers] = points[i];
      y_out[outliers++] = y[i];
    }
  }
  datamunge_status status = datamunge_plot_abline(plot, 2.5, 0, light, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(plot, -2.5, 0, light, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(plot, 0, 0, light, 1);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, points, n, y, n, (datamunge_text){0},
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 3);
  if (status == DATAMUNGE_OK && outliers)
    status = datamunge_plot_points(plot, x_out, outliers, y_out, outliers, (datamunge_text){0},
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 4);
  datamunge_free(points);
  DATAMUNGE_TRY(status);
  char subtitle[64];
  display_format(subtitle, sizeof subtitle, "%zu beyond ±2.5 (red)", outliers);
  return survival_titles(plot, datamunge_text_of("Deviance residuals"), subtitle, datamunge_text_of("Record"),
      "Deviance residual");
}

/** @brief Shades the restricted mean and draws an arm's full Kaplan–Meier curve. */
static datamunge_status rmst_arm(datamunge_plot_PlotBuilder* plot, const datamunge_stats_KaplanMeierEstimate* km,
    datamunge_text name, size_t index, double mean, double tau, double end) {
  const size_t n = km->n_points;
  if (n > (SIZE_MAX - 8) / 6) return no_memory();
  const size_t capacity = 2 * n + 4;
  double* coordinates = allocate(2 * n + 2 * capacity, sizeof(double));
  if (!coordinates) return no_memory();
  double* t = coordinates;
  double* v = t + n;
  double* x = v + n;
  double* y = x + capacity;
  for (size_t i = 0; i < n; ++i) {
    t[i] = km->points[i].time;
    v[i] = km->points[i].survival;
  }
  size_t used = step_coordinates(t, v, n, true, 1, tau, 0, x, y);
  x[used] = tau;
  x[used + 1] = y[used] = y[used + 1] = 0;
  const datamunge_plot_RGB color = datamunge_plot_class_color(index);
  datamunge_status status = datamunge_plot_polygon(plot, x, used + 2, y, used + 2, transparent(color, .18), true);
  if (status == DATAMUNGE_OK) {
    char suffix[384];
    display_format(suffix, sizeof suffix, ": RMST %.2f", mean);
    datamunge_text_buffer label = {0};
    datamunge_text_append(&label, name);
    datamunge_text_append(&label, datamunge_text_of(suffix));
    used = step_coordinates(t, v, n, true, 1, end, 0, x, y);
    status = label.failed ? no_memory() :
        datamunge_plot_line(plot, x, used, y, used, (datamunge_text){label.data, label.size}, color, 2);
    datamunge_text_buffer_free(&label);
  }
  datamunge_free(coordinates);
  return status;
}

datamunge_status datamunge_stats_plot_rmst(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalPlotSample* sample, double tau, double confidence) {
  if (sample && sample->group_count && sample->group_count != sample->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rmst: one group per observation");
  if (!sample || !sample->group_count || !sample->observations || !sample->groups)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rmst: exactly two groups");
  const int first = sample->groups[0];
  size_t different = 1;
  while (different < sample->count && sample->groups[different] == first) ++different;
  if (different == sample->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rmst: exactly two groups");
  const int second = sample->groups[different];
  const int lower = first < second ? first : second;
  size_t lower_count = 0;
  for (size_t i = 0; i < sample->count; ++i) {
    if (sample->groups[i] != first && sample->groups[i] != second)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rmst: exactly two groups");
    if (sample->groups[i] == lower) ++lower_count;
  }
  if (sample->label_count != 2 || !sample->labels
      || (sample->labels[0].size && !sample->labels[0].data)
      || (sample->labels[1].size && !sample->labels[1].data)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rmst: one label per group");
  }
  datamunge_stats_RmstComparison cmp;
  DATAMUNGE_TRY(datamunge_stats_rmst_compare(sample->observations, sample->count, sample->groups, sample->group_count,
      tau, confidence, &cmp));
  datamunge_stats_SurvivalObservation* ordered = allocate(sample->count, sizeof(*ordered));
  if (!ordered) return no_memory();
  size_t offset[2] = {0, lower_count};
  for (size_t i = 0; i < sample->count; ++i)
    ordered[offset[sample->groups[i] != lower]++] = sample->observations[i];
  const double max_followup = max_time(sample);
  const double end = max_followup < tau ? tau : max_followup;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < 2; ++i) {
    datamunge_stats_KaplanMeierEstimate km = {0};
    const size_t begin = i ? lower_count : 0;
    const size_t count = i ? sample->count - lower_count : lower_count;
    status = datamunge_stats_kaplan_meier(ordered + begin, count, &km);
    if (status == DATAMUNGE_OK) status = rmst_arm(plot, &km, sample->labels[i], i, cmp.arms[i].rmst, tau, end);
    datamunge_stats_KaplanMeierEstimate_clear(&km);
  }
  datamunge_free(ordered);
  DATAMUNGE_TRY(status);
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  char threshold[48];
  display_format(threshold, sizeof threshold, "τ = %g", tau);
  status = datamunge_plot_abline_v(plot, tau, ink, 1.2);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_text(plot, tau - .05 * end, 1.04, datamunge_text_of(threshold), ink, 12, .5);
  DATAMUNGE_TRY(status);
  char p[48], subtitle[1152];
  const datamunge_stats_RmstContrast d = cmp.difference;
  display_p_value(d.p_value, p, sizeof p);
  display_format(subtitle, sizeof subtitle, "shaded areas up to τ; difference %.2f (%.0f%% CI %.2f to %.2f), %s",
      d.estimate, 100 * confidence, d.lower, d.upper, p);
  status = survival_titles(plot, datamunge_text_of("Restricted mean survival"), subtitle, datamunge_text_of("Time"),
      "Survival probability");
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.22);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_x_limits(settings, 0, end);
  const double positions[] = {0, .25, .5, .75, 1};
  const datamunge_text ticks[] = {{"0", 1}, {"0.25", 4}, {"0.5", 3}, {"0.75", 4}, {"1", 1}};
  if (status == DATAMUNGE_OK) status = datamunge_plot_y_ticks(plot, positions, 5, ticks, 5);
  return status;
}

datamunge_status datamunge_stats_plot_turnbull(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_TurnbullInterval* intervals, size_t count) {
  if (!count || !intervals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_turnbull: no intervals");
  double maximum = 0;
  for (size_t i = 0; i < count; ++i) {
    if (maximum < intervals[i].lower) maximum = intervals[i].lower;
    if (isfinite(intervals[i].upper) && maximum < intervals[i].upper) maximum = intervals[i].upper;
  }
  const double end = maximum > 0 ? 1.1 * maximum : 1;
  const double first = intervals[0].lower < 0 ? intervals[0].lower : 0;
  if (count == SIZE_MAX) return no_memory();
  double* segments = allocate(count + 1, 3 * sizeof(double));
  if (!segments) return no_memory();
  double* left = segments;
  double* right = left + count + 1;
  double* y = right + count + 1;
  double survival = 1, previous = first;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i) {
    const double lower = intervals[i].lower;
    const double upper = isfinite(intervals[i].upper) ? intervals[i].upper : end;
    const double remaining = survival - intervals[i].mass;
    const double after = remaining > 0 ? remaining : 0;
    left[i] = previous;
    right[i] = lower;
    y[i] = survival;
    status = datamunge_plot_rectangles(plot, &lower, 1, &after, 1, &upper, 1, &survival, 1,
        datamunge_text_of(i ? "" : "indeterminate"), transparent(grey, .3));
    survival = after;
    previous = upper;
  }
  size_t n = count;
  if (previous < end) {
    left[n] = previous;
    right[n] = end;
    y[n++] = survival;
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_segments(plot, left, n, y, n, right, n, y, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 2.2);
  datamunge_free(segments);
  DATAMUNGE_TRY(status);
  char subtitle[160];
  display_format(subtitle, sizeof subtitle,
      "%zu support intervals; grey boxes: the mass falls somewhere inside, the estimate does not say where", count);
  DATAMUNGE_TRY(survival_titles(plot, datamunge_text_of("Turnbull estimate"), subtitle, datamunge_text_of("Time"),
      "Survival probability"));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.1));
  return datamunge_plot_PlotSettings_set_x_limits(settings, first, end);
}

/** @brief Checks controls shared by all adjusted survival figures. */
static datamunge_status validate_profiles(const datamunge_stats_SurvivalProfiles* profiles, double horizon) {
  if (!profiles || !profiles->count || profiles->count != profiles->label_count || !profiles->rows || !profiles->labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: one label per profile");
  if (!(horizon > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: horizon must be positive");
  return DATAMUNGE_OK;
}

/** @brief Borrows a profile or copies a strided row into reusable prediction storage. */
static datamunge_status profile_row(const datamunge_stats_SurvivalProfiles* profiles, size_t index,
    size_t width, double** scratch, const double** data) {
  const datamunge_cvec_f64 values = profiles->rows[index];
  if (values.size != width || (width && !values.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: one value per covariate in each profile");
  if (profiles->labels[index].size && !profiles->labels[index].data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: missing label text");
  if (values.stride == 1 || !width) {
    *data = values.data;
    return DATAMUNGE_OK;
  }
  if (!*scratch) *scratch = allocate(width, sizeof(double));
  if (!*scratch) return no_memory();
  for (size_t j = 0; j < width; ++j) (*scratch)[j] = datamunge_cvec_f64_get(values, j);
  *data = *scratch;
  return DATAMUNGE_OK;
}

/** @brief Applies the five survival-probability labels at quarter intervals. */
static datamunge_status survival_probability_ticks(datamunge_plot_PlotBuilder* plot) {
  const double at[] = {0, .25, .5, .75, 1};
  const datamunge_text text[] = {{"0", 1}, {"0.25", 4}, {"0.5", 3}, {"0.75", 4}, {"1", 1}};
  return datamunge_plot_y_ticks(plot, at, 5, text, 5);
}

/** @brief Labels adjusted curves and reserves space above them for the legend. */
static datamunge_status adjusted_axes(datamunge_plot_PlotBuilder* plot, const char* subtitle, size_t count,
    double horizon) {
  DATAMUNGE_TRY(survival_titles(plot, datamunge_text_of("Adjusted survival"), subtitle, datamunge_text_of("Time"),
      "Survival probability"));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.08 + .07 * (double)count));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, horizon));
  return survival_probability_ticks(plot);
}

/** @brief Draws the Cox step curves from either native representation of the fitted baseline. */
static datamunge_status adjusted_cox(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoxCountingFit* counting, const datamunge_stats_CoxPHFit* ph, int stratum,
    const double* times, size_t n_times, size_t width, const datamunge_stats_SurvivalProfiles* profiles, double horizon) {
  double* predictions = n_times ? allocate(n_times, sizeof(double)) : NULL;
  if (n_times && !predictions) return no_memory();
  double* scratch = NULL;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < profiles->count && status == DATAMUNGE_OK; ++i) {
    const double* covariates;
    status = profile_row(profiles, i, width, &scratch, &covariates);
    for (size_t j = 0; j < n_times && status == DATAMUNGE_OK; ++j) {
      if (counting) status = datamunge_stats_CoxCountingFit_predict_survival(counting, times[j], covariates,
          width, stratum, &predictions[j]);
      else status = datamunge_stats_CoxPHFit_predict_survival(ph, times[j], covariates, width, &predictions[j]);
    }
    if (status == DATAMUNGE_OK)
      status = step_line(plot, times, predictions, n_times, true, 1, horizon, profiles->labels[i],
          datamunge_plot_class_color(i));
  }
  datamunge_free(scratch);
  datamunge_free(predictions);
  DATAMUNGE_TRY(status);
  return adjusted_axes(plot, "Cox model: S(t | x) = S₀(t)^exp(β · (x − mean x))", profiles->count, horizon);
}

datamunge_status datamunge_stats_plot_adjusted_cox_counting(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoxCountingFit* fit, const datamunge_stats_SurvivalProfiles* profiles,
    double horizon, int stratum) {
  DATAMUNGE_TRY(validate_profiles(profiles, horizon));
  if (fit)
    for (size_t i = 0; i < fit->n_baselines; ++i) {
      const datamunge_stats_CoxBaseline* baseline = &fit->baselines[i];
      if (baseline->stratum == stratum)
        return adjusted_cox(plot, fit, NULL, stratum, baseline->event_times, baseline->n_event_times, fit->p,
            profiles, horizon);
    }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: unknown stratum");
}

datamunge_status datamunge_stats_plot_adjusted_cox_ph(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoxPHFit* fit, const datamunge_stats_SurvivalProfiles* profiles, double horizon) {
  DATAMUNGE_TRY(validate_profiles(profiles, horizon));
  if (!fit) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: missing Cox fit");
  return adjusted_cox(plot, NULL, fit, 0, fit->event_times, fit->n_event_times, fit->p, profiles, horizon);
}

/** @brief Display name for the fitted AFT error distribution, or NULL for an invalid value. */
static const char* aft_plot_name(datamunge_stats_AftDistribution distribution) {
  switch (distribution) {
    case DATAMUNGE_STATS_AFT_WEIBULL: return "Weibull";
    case DATAMUNGE_STATS_AFT_EXPONENTIAL: return "exponential";
    case DATAMUNGE_STATS_AFT_LOGNORMAL: return "lognormal";
    case DATAMUNGE_STATS_AFT_LOGLOGISTIC: return "log-logistic";
    default: return NULL;
  }
}

datamunge_status datamunge_stats_plot_adjusted_aft(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_AftFit* fit, const datamunge_stats_SurvivalProfiles* profiles, double horizon) {
  DATAMUNGE_TRY(validate_profiles(profiles, horizon));
  if (!fit || !fit->coefficient_count || !fit->coefficients)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: one value per covariate in each profile");
  const char* name = aft_plot_name(fit->distribution);
  if (!name) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_adjusted_survival: unknown AFT distribution");
  double* medians = allocate(profiles->count, 2 * sizeof(double));
  if (!medians) return no_memory();
  double* median_y = medians + profiles->count;
  double* scratch = NULL;
  double time[201] = {0}, survival[201] = {1};
  datamunge_stats_detail_linspace(horizon / 400, horizon, 200, time + 1);
  size_t count = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < profiles->count && status == DATAMUNGE_OK; ++i) {
    const double* values;
    const size_t width = fit->coefficient_count - 1;
    status = profile_row(profiles, i, width, &scratch, &values);
    for (size_t j = 1; j < 201 && status == DATAMUNGE_OK; ++j)
      status = datamunge_stats_aft_predict_survival(fit->distribution, fit->coefficients, fit->coefficient_count,
          fit->scale, time[j], values, width, &survival[j]);
    if (status == DATAMUNGE_OK)
      status = datamunge_plot_line(plot, time, 201, survival, 201, profiles->labels[i], datamunge_plot_class_color(i), 2);
    double median = 0;
    if (status == DATAMUNGE_OK)
      status = datamunge_stats_aft_predict_quantile(fit->distribution, fit->coefficients, fit->coefficient_count,
          fit->scale, values, width, .5, &median);
    if (status == DATAMUNGE_OK && median <= horizon) {
      medians[count] = median;
      median_y[count++] = .5;
    }
  }
  if (status == DATAMUNGE_OK && count)
    status = datamunge_plot_points(plot, medians, count, median_y, count, (datamunge_text){0},
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 4);
  datamunge_free(scratch);
  datamunge_free(medians);
  DATAMUNGE_TRY(status);
  char subtitle[64];
  display_format(subtitle, sizeof subtitle, "%s AFT model; dots mark predicted medians", name);
  return adjusted_axes(plot, subtitle, profiles->count, horizon);
}

/** @brief Predicted survival of the standardized AFT errors at one residual. */
static datamunge_status aft_error_survival(datamunge_stats_AftDistribution distribution, double x, double* out) {
  if (distribution == DATAMUNGE_STATS_AFT_LOGNORMAL) {
    double cdf;
    DATAMUNGE_TRY(datamunge_random_normal_cdf(x, 0, 1, &cdf));
    *out = 1 - cdf;
  } else if (distribution == DATAMUNGE_STATS_AFT_LOGLOGISTIC) *out = 1 / (1 + exp(x));
  else *out = exp(-exp(x));
  return DATAMUNGE_OK;
}

/** @brief Transforms an empirical survival probability to a standardized AFT residual. */
static datamunge_status aft_probability_coordinate(datamunge_stats_AftDistribution distribution, double s, double* out) {
  if (distribution == DATAMUNGE_STATS_AFT_LOGNORMAL)
    return datamunge_random_normal_quantile(1 - s, 0, 1, out);
  if (distribution == DATAMUNGE_STATS_AFT_LOGLOGISTIC) *out = log((1 - s) / s);
  else *out = log(-log(s));
  return DATAMUNGE_OK;
}

/** @brief Labels an AFT probability plot with the transform appropriate to its fitted family. */
static const char* aft_probability_axis(datamunge_stats_AftDistribution distribution) {
  if (distribution == DATAMUNGE_STATS_AFT_LOGNORMAL) return "Φ⁻¹(1 − S)";
  if (distribution == DATAMUNGE_STATS_AFT_LOGLOGISTIC) return "log((1 − S)/S)";
  return "log(−log S)";
}

/** @brief Draws the empirical and fitted survival curves and the transformed residuals. */
static datamunge_status aft_residual_panels(datamunge_plot_PlotBuilder* survival, datamunge_plot_PlotBuilder* probability,
    const datamunge_stats_KaplanMeierEstimate* km, datamunge_stats_AftDistribution distribution,
    const char* name, double minimum, double maximum) {
  const size_t n = km->n_points;
  if (n > (SIZE_MAX - 4) / 6) return no_memory();
  const size_t capacity = 2 * n + 2;
  double* data = allocate(2 * n + 2 * capacity, sizeof(double));
  if (!data) return no_memory();
  double* times = data;
  double* values = times + n;
  double* x = values + n;
  double* y = x + capacity;
  for (size_t i = 0; i < n; ++i) {
    times[i] = km->points[i].time + minimum;
    values[i] = km->points[i].survival;
  }
  const double pad = .05 * (maximum - minimum + 1e-9);
  const double left = minimum - pad, right = maximum + pad;
  const size_t curve = step_coordinates(times, values, n, true, 1, right, left, x, y);
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  datamunge_status status = datamunge_plot_line(survival, x, curve, y, curve,
      datamunge_text_of("Kaplan–Meier of residuals"), blue, 2);
  size_t used = 0;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    if (!km->points[i].events || !(values[i] > 0 && values[i] < 1)) continue;
    x[used] = times[i];
    status = aft_probability_coordinate(distribution, values[i], &y[used++]);
  }
  if (status == DATAMUNGE_OK && used) {
    double x_min = x[0], y_min = y[0], x_max = x[0], y_max = y[0];
    for (size_t i = 1; i < used; ++i) {
      if (x[i] < x_min) x_min = x[i];
      if (y[i] < y_min) y_min = y[i];
      if (x[i] > x_max) x_max = x[i];
      if (y[i] > y_max) y_max = y[i];
    }
    const double identity[] = {y_min < x_min ? y_min : x_min, x_max < y_max ? y_max : x_max};
    status = datamunge_plot_line(probability, identity, 2, identity, 2, datamunge_text_of("identity"), red, 1.5);
    if (status == DATAMUNGE_OK)
      status = datamunge_plot_points(probability, x, used, y, used, (datamunge_text){0},
          (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 4);
  }
  datamunge_free(data);
  DATAMUNGE_TRY(status);

  double grid[200], expected[200];
  datamunge_stats_detail_linspace(left, right, 200, grid);
  for (size_t i = 0; i < 200; ++i) DATAMUNGE_TRY(aft_error_survival(distribution, grid[i], &expected[i]));
  char label[48], subtitle[128];
  display_format(label, sizeof label, "%s error survival", name);
  display_format(subtitle, sizeof subtitle, "residual Kaplan–Meier, transformed; on the line if %s errors fit", name);
  const datamunge_text residual = datamunge_text_of("Standardized residual");
  DATAMUNGE_TRY(datamunge_plot_line(survival, grid, 200, expected, 200, datamunge_text_of(label), red, 2));
  DATAMUNGE_TRY(survival_titles(survival, datamunge_text_of("Residual survival"),
      "residuals (log t − x·β)/σ, censored as the times", residual, "Survival probability"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(survival), 0, 1.22));
  DATAMUNGE_TRY(survival_probability_ticks(survival));
  DATAMUNGE_TRY(survival_titles(probability, datamunge_text_of("Probability plot"), subtitle, residual,
      aft_probability_axis(distribution)));
  return datamunge_plot_PlotSettings_set_aspect(datamunge_plot_settings(probability), 1);
}

datamunge_status datamunge_stats_plot_aft_check(datamunge_plot_PlotBuilder* survival,
    datamunge_plot_PlotBuilder* probability, const datamunge_stats_AftFit* fit,
    const datamunge_stats_CensoredTime* times, size_t count, datamunge_cmat_f64 covariates) {
  if (!fit || !count || !times || covariates.rows != count || !fit->coefficient_count
      || fit->coefficient_count - 1 != covariates.cols || !fit->coefficients || (covariates.cols && !covariates.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_aft_check: times, covariates and fit do not match");
  const char* name = aft_plot_name(fit->distribution);
  if (!name) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_aft_check: unknown AFT distribution");
  datamunge_stats_SurvivalObservation* shifted = allocate(count, sizeof(*shifted));
  if (!shifted) return no_memory();
  double minimum = 0, maximum = 0;
  for (size_t i = 0; i < count; ++i) {
    const bool exact = times[i].lower == times[i].upper;
    if (!(exact || isinf(times[i].upper)) || !(times[i].lower > 0)) {
      datamunge_free(shifted);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_aft_check: times must be positive, exact or right-censored");
    }
    double eta = fit->coefficients[0];
    for (size_t j = 0; j < covariates.cols; ++j)
      eta += fit->coefficients[j + 1] * datamunge_cmat_f64_get(covariates, i, j);
    const double residual = (log(times[i].lower) - eta) / fit->scale;
    shifted[i] = (datamunge_stats_SurvivalObservation){residual, exact};
    if (!i || residual < minimum) minimum = residual;
    if (!i || residual > maximum) maximum = residual;
  }
  for (size_t i = 0; i < count; ++i) shifted[i].time -= minimum;
  datamunge_stats_KaplanMeierEstimate km = {0};
  datamunge_status status = datamunge_stats_kaplan_meier(shifted, count, &km);
  datamunge_free(shifted);
  if (status == DATAMUNGE_OK)
    status = aft_residual_panels(survival, probability, &km, fit->distribution, name, minimum, maximum);
  datamunge_stats_KaplanMeierEstimate_clear(&km);
  return status;
}

datamunge_status datamunge_stats_plot_survival_calibration(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalObservation* observations, size_t count, datamunge_cvec_f64 predicted,
    double horizon, size_t groups) {
  if (!count || predicted.size != count || !predicted.data || !observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_calibration: one prediction per observation");
  if (groups < 2 || groups > count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_calibration: groups must be in [2, n]");
  for (size_t i = 0; i < count; ++i) {
    const double p = datamunge_cvec_f64_get(predicted, i);
    if (!(p >= 0 && p <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_survival_calibration: predictions must be in [0, 1]");
  }
  size_t* order = allocate(count, sizeof(*order));
  double* points = allocate(groups, 4 * sizeof(double));
  const size_t block = count / groups + (count % groups != 0);
  datamunge_stats_SurvivalObservation* observations_at = allocate(block, sizeof(*observations_at));
  datamunge_status status = DATAMUNGE_OK;
  if (!order || !points || !observations_at) {
    status = no_memory();
    goto done;
  }
  status = datamunge_plot_interval_order(predicted, true, order);
  double* x = points;
  double* y = x + groups;
  double* lo = y + groups;
  double* hi = lo + groups;
  for (size_t j = 0; j < groups && status == DATAMUNGE_OK; ++j) {
    const size_t begin = j * count / groups, end = (j + 1) * count / groups;
    double mean = 0;
    for (size_t k = begin; k < end; ++k) {
      observations_at[k - begin] = observations[order[k]];
      mean += datamunge_cvec_f64_get(predicted, order[k]);
    }
    x[j] = mean / (double)(end - begin);
    datamunge_stats_KaplanMeierEstimate km = {0};
    status = datamunge_stats_kaplan_meier(observations_at, end - begin, &km);
    double s = 1, se = 0;
    for (size_t k = 0; k < km.n_points && km.points[k].time <= horizon; ++k) {
      s = km.points[k].survival;
      se = km.points[k].standard_error;
    }
    datamunge_stats_KaplanMeierEstimate_clear(&km);
    y[j] = s;
    const double lower = s - 1.96 * se, upper = s + 1.96 * se;
    lo[j] = lower > 0 ? lower : 0;
    hi[j] = upper < 1 ? upper : 1;
  }
  if (status != DATAMUNGE_OK) goto done;
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE;
  const double identity[] = {0, 1};
  status = datamunge_plot_line(plot, identity, 2, identity, 2, datamunge_text_of("perfect calibration"), light, 1.2);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_segments(plot, x, groups, lo, groups, x, groups, hi, groups, blue, 1.5);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_line(plot, x, groups, y, groups, (datamunge_text){0}, blue, 1);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, x, groups, y, groups, datamunge_text_of("Kaplan–Meier by group"), blue, 5);
  if (status != DATAMUNGE_OK) goto done;
  char title[64], subtitle[96];
  display_format(title, sizeof title, "Calibration at t = %g", horizon);
  display_format(subtitle, sizeof subtitle, "%zu groups by predicted survival; 95%% Greenwood intervals", groups);
  status = survival_titles(plot, datamunge_text_of(title), subtitle, datamunge_text_of("Mean predicted survival"),
      "Observed survival (Kaplan–Meier)");
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.12);
  if (status == DATAMUNGE_OK) status = survival_probability_ticks(plot);
  if (status == DATAMUNGE_OK) datamunge_plot_PlotSettings_set_size(settings, 640, 640);
done:
  datamunge_free(observations_at);
  datamunge_free(points);
  datamunge_free(order);
  return status;
}

/** @brief Updates a figure's upper extent from a score trajectory in grid order. */
static double score_extent(double top, const double* values, size_t count) {
  if (!count) return top;
  double maximum = values[0];
  for (size_t i = 1; i < count; ++i)
    if (maximum < values[i]) maximum = values[i];
  return top < maximum ? maximum : top;
}

datamunge_status datamunge_stats_plot_prediction_error(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalObservation* observations, size_t count, const datamunge_cmat_f64* models,
    size_t model_count, const datamunge_text* names, size_t name_count, datamunge_cvec_f64 times) {
  if (!model_count || model_count != name_count || !models || !names)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_prediction_error: one name per model");
  if ((count && !observations) || (times.size && !times.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_prediction_error: missing observations or times");
  const size_t n = times.size;
  const bool pack = n && times.stride != 1;
  double* scores = allocate(n, (pack ? 3 : 2) * sizeof(double));
  if (!scores) return no_memory();
  const double* grid = times.data;
  if (pack) {
    double* time_values = scores + 2 * n;
    for (size_t i = 0; i < n; ++i) time_values[i] = datamunge_cvec_f64_get(times, i);
    grid = time_values;
  }
  double* baseline = scores + n;
  datamunge_text_buffer subtitle = {0};
  datamunge_text_append(&subtitle, datamunge_text_of("Brier score over time; "));
  datamunge_status status = DATAMUNGE_OK;
  double top = 0;
  for (size_t m = 0; m < model_count && status == DATAMUNGE_OK; ++m) {
    if (names[m].size && !names[m].data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_prediction_error: missing label text");
      break;
    }
    datamunge_stats_BrierSummary summary;
    status = datamunge_stats_brier_score(observations, count, models[m], grid, n, scores, baseline, &summary);
    if (status != DATAMUNGE_OK) break;
    char ibs[384], skill[384];
    if (!m) {
      display_format(ibs, sizeof ibs, "Kaplan–Meier (IBS %.3f)", summary.null_integrated);
      status = datamunge_plot_line(plot, grid, n, baseline, n, datamunge_text_of(ibs), grey, 2);
      top = score_extent(top, baseline, n);
    }
    if (status != DATAMUNGE_OK) break;
    datamunge_text_buffer label = {0};
    display_format(ibs, sizeof ibs, " (IBS %.3f)", summary.integrated);
    datamunge_text_append(&label, names[m]);
    datamunge_text_append(&label, datamunge_text_of(ibs));
    status = label.failed ? no_memory() : datamunge_plot_line(plot, grid, n, scores, n,
        (datamunge_text){label.data, label.size}, datamunge_plot_class_color(m), 2);
    datamunge_text_buffer_free(&label);
    top = score_extent(top, scores, n);
    if (m) datamunge_text_append(&subtitle, datamunge_text_of("; "));
    datamunge_text_append(&subtitle, names[m]);
    display_format(skill, sizeof skill, " skill %.1f%%", 100 * summary.explained);
    datamunge_text_append(&subtitle, datamunge_text_of(skill));
  }
  datamunge_free(scores);
  if (status == DATAMUNGE_OK) {
    if (subtitle.failed) status = no_memory();
    else {
      status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, (datamunge_text){subtitle.data, subtitle.size});
      if (status == DATAMUNGE_OK)
        status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Prediction error"));
      if (status == DATAMUNGE_OK)
        status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Time"));
      if (status == DATAMUNGE_OK)
        status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Brier score"));
      if (status == DATAMUNGE_OK)
        status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0,
            top * (1.15 + .1 * (double)model_count));
    }
  }
  datamunge_text_buffer_free(&subtitle);
  return status;
}

/** @brief Grouped row indices, retaining input order within each group. */
typedef struct RowGroups {
  GroupIndex* members; /**< Sorted indices, NULL for one implicit group. */
  Group* groups;      /**< Contiguous slices of the ordering. */
  size_t count;       /**< Number of groups. */
} RowGroups;

/** @brief Builds sorted group slices for an array of display labels. */
static datamunge_status row_groups(const int* labels, size_t label_count, size_t rows, const char* who, RowGroups* out) {
  if (label_count && (label_count != rows || !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one group per observation", who);
  out->groups = allocate(label_count ? rows : 1, sizeof(*out->groups));
  if (!out->groups) return no_memory();
  if (!label_count) {
    out->groups[0] = (Group){0, 0, rows};
    out->count = 1;
    return DATAMUNGE_OK;
  }
  out->members = allocate(rows, sizeof(*out->members));
  if (!out->members) return no_memory();
  for (size_t i = 0; i < rows; ++i) out->members[i] = (GroupIndex){labels[i], i};
  qsort(out->members, rows, sizeof(*out->members), compare_group);
  for (size_t i = 0; i < rows; ++i) {
    const int label = out->members[i].label;
    if (!i || label != out->members[i - 1].label) out->groups[out->count++] = (Group){label, i, 0};
    ++out->groups[out->count - 1].count;
  }
  return DATAMUNGE_OK;
}

/** @brief Looks up a row in a grouped slice, or directly in an implicitly grouped input. */
static size_t grouped_row(const RowGroups* groups, size_t ordered) {
  return groups->members ? groups->members[ordered].row : ordered;
}

/** @brief Formats or borrows a display group label using the common survival convention. */
static datamunge_status row_group_label(const RowGroups* rows, size_t index, const datamunge_text* names,
    size_t count, const char* who, char* buffer, size_t capacity, datamunge_text* out) {
  return plot_group_label(names, count, rows->groups, rows->count, index, who, buffer, capacity, out);
}

/** @brief Labels a probability panel and configures its fixed time and probability axes. */
static datamunge_status probability_axes(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    const char* subtitle, const char* y, double end, double top, bool quartiles) {
  DATAMUNGE_TRY(survival_titles(plot, title, subtitle, datamunge_text_of("Time"), y));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, top));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, end));
  return quartiles ? survival_probability_ticks(plot) : DATAMUNGE_OK;
}

/** @brief Draws stacked state probabilities or cumulative incidence, with an optional event-free band. */
static datamunge_status stacked_probabilities(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 times,
    datamunge_cvec_f64 initial, datamunge_cmat_f64 values, size_t offset, const datamunge_text* names,
    size_t count, double end, bool event_free) {
  if (times.size == SIZE_MAX) return no_memory();
  const size_t n = times.size + 1;
  double* data = allocate(n, 3 * sizeof(double));
  if (!data) return no_memory();
  double* x = data;
  double* below = x + n;
  double* above = below + n;
  x[0] = below[0] = 0;
  for (size_t i = 1; i < n; ++i) {
    x[i] = datamunge_cvec_f64_get(times, i - 1);
    below[i] = 0;
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t k = 0; k < count && status == DATAMUNGE_OK; ++k) {
    const size_t col = k + offset;
    above[0] = below[0];
    if (initial.size) above[0] += datamunge_cvec_f64_get(initial, col);
    for (size_t i = 1; i < n; ++i)
      above[i] = below[i] + (col < values.cols ? datamunge_cmat_f64_get(values, i - 1, col) : 0);
    status = step_ribbon(plot, x, below, above, n, end, transparent(datamunge_plot_class_color(k), .75));
    double* swap = below;
    below = above;
    above = swap;
  }
  if (status == DATAMUNGE_OK && event_free) {
    for (size_t i = 0; i < n; ++i) above[i] = 1;
    status = step_ribbon(plot, x, below, above, n, end, transparent(light, .35));
  }
  datamunge_free(data);
  for (size_t k = 0; k < count && status == DATAMUNGE_OK; ++k) {
    const datamunge_plot_RGB color = datamunge_plot_class_color(k);
    status = datamunge_plot_legend(plot, names + k, 1, &color, 1);
  }
  if (status == DATAMUNGE_OK && event_free) {
    const datamunge_text label = datamunge_text_of("event-free");
    status = datamunge_plot_legend(plot, &label, 1, &light, 1);
  }
  return status;
}

datamunge_status datamunge_stats_plot_state_occupation(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 times, datamunge_cvec_f64 initial, datamunge_cmat_f64 probabilities,
    const datamunge_text* states, size_t count) {
  if (probabilities.cols != count || initial.size != count || (count && (!states || !initial.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_state_occupation: one name per state");
  if (probabilities.rows != times.size || (times.size && (!times.data || (count && !probabilities.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_state_occupation: one probability row per time");
  const double last = times.size ? datamunge_cvec_f64_get(times, times.size - 1) : 0;
  const double end = last > 0 ? last : 1;
  DATAMUNGE_TRY(stacked_probabilities(plot, times, initial, probabilities, 0, states, count, end, false));
  return probability_axes(plot, datamunge_text_of("State occupation"),
      "Aalen–Johansen probabilities stacked by state; each slice sums to 1", "Probability", end, 1.06 + .07 * (double)count,
      true);
}

/** @brief Draws the cumulative incidence of one cause, overlaying the group estimates. */
static datamunge_status incidence_curves(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_AalenJohansenEstimate* estimates, const RowGroups* rows,
    const datamunge_text* labels, size_t label_count, const datamunge_stats_GrayTests* tests,
    datamunge_text cause, size_t code, double end) {
  double top = 0;
  for (size_t i = 0; i < rows->count; ++i) {
    const datamunge_stats_AalenJohansenEstimate* est = &estimates[i];
    const size_t n = est->time_count;
    double* values = allocate(n, sizeof(*values));
    if (!values) return no_memory();
    for (size_t j = 0; j < n; ++j)
      values[j] = code < est->states ? est->probabilities[j * est->states + code] : 0;
    char buffer[64];
    datamunge_text label = {0};
    datamunge_status status = row_group_label(rows, i, labels, label_count, "plot_cumulative_incidence",
        buffer, sizeof buffer, &label);
    if (status == DATAMUNGE_OK)
      status = step_line(plot, est->times, values, n, true, 0, end, label, datamunge_plot_class_color(i));
    if (n && top < values[n - 1]) top = values[n - 1];
    datamunge_free(values);
    DATAMUNGE_TRY(status);
  }
  char text[448];
  const char* subtitle = "Aalen–Johansen cumulative incidence";
  for (size_t i = 0; i < tests->count; ++i)
    if ((size_t)tests->causes[i] == code) {
      char p[64];
      display_p_value(tests->p_values[i], p, sizeof p);
      display_format(text, sizeof text, "Gray's test χ² = %.2f on %zu df, %s", tests->statistics[i], tests->df, p);
      subtitle = text;
      break;
    }
  const double extent = (top < .05 ? .05 : top) * (1.15 + .1 * (double)rows->count);
  return probability_axes(plot, cause, subtitle, "Cumulative incidence", end, extent < 1 ? extent : 1, false);
}

datamunge_status datamunge_stats_plot_cumulative_incidence(
    const datamunge_stats_CompetingRiskObservation* observations, size_t count, const int* groups, size_t group_count,
    const datamunge_text* causes, size_t cause_count, const datamunge_text* labels, size_t label_count,
    bool stacked, datamunge_plot_FacetPanel panel, void* context, datamunge_plot_SmallMultipleGrid* grid) {
  if (!count || !cause_count || !observations || !causes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cumulative_incidence: no observations or causes");
  const char* who = "plot_cumulative_incidence";
  double end = 0;
  for (size_t i = 0; i < count; ++i) {
    if (observations[i].cause < 0 || (size_t)observations[i].cause > cause_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cumulative_incidence: one name per cause");
    if (end < observations[i].time) end = observations[i].time;
  }
  if (!panel || !grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cumulative_incidence: missing panel provider or output");
  RowGroups rows = {0};
  datamunge_stats_GrayTests tests = {0};
  datamunge_stats_AalenJohansenEstimate* estimates = NULL;
  datamunge_stats_CompetingRiskObservation* selected = NULL;
  datamunge_status status = row_groups(groups, group_count, count, who, &rows);
  if (status != DATAMUNGE_OK) goto done;
  estimates = datamunge_calloc(rows.count, sizeof(*estimates));
  if (rows.count > 1) selected = allocate(count, sizeof(*selected));
  if (!estimates || (rows.count > 1 && !selected)) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < rows.count && status == DATAMUNGE_OK; ++i) {
    const Group* g = &rows.groups[i];
    if (selected)
      for (size_t k = 0; k < g->count; ++k) selected[k] = observations[grouped_row(&rows, g->begin + k)];
    status = datamunge_stats_cumulative_incidence(selected ? selected : observations, g->count, &estimates[i]);
  }
  if (!stacked && rows.count > 1 && status == DATAMUNGE_OK)
    status = datamunge_stats_gray_test(observations, count, groups, group_count, 0, NULL, 0, &tests);
  const size_t n = stacked ? rows.count : cause_count;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    datamunge_plot_PlotBuilder plot;
    status = panel(context, i, &plot);
    if (status != DATAMUNGE_OK) break;
    if (stacked) {
      const datamunge_stats_AalenJohansenEstimate* est = &estimates[i];
      status = stacked_probabilities(&plot, datamunge_cvec_f64_of(est->times, est->time_count),
          (datamunge_cvec_f64){0}, datamunge_cmat_f64_of(est->probabilities, est->time_count, est->states),
          1, causes, cause_count, end, true);
      char buffer[64];
      datamunge_text title = {0};
      if (status == DATAMUNGE_OK)
        status = row_group_label(&rows, i, labels, label_count, who, buffer, sizeof buffer, &title);
      if (status == DATAMUNGE_OK)
        status = probability_axes(&plot, title, "cumulative incidence stacked by cause",
            "Probability", end, 1.06 + .07 * (double)(cause_count + 1), true);
    } else status = incidence_curves(&plot, estimates, &rows, labels, label_count, &tests, causes[i], i + 1, end);
  }
  if (status == DATAMUNGE_OK) {
    const size_t cols = n < 3 ? n : 3, nrows = (n + cols - 1) / cols;
    *grid = (datamunge_plot_SmallMultipleGrid){nrows, cols, 560 * cols, 460 * nrows};
  }
done:
  if (estimates)
    for (size_t i = 0; i < rows.count; ++i) datamunge_stats_AalenJohansenEstimate_clear(&estimates[i]);
  datamunge_free(selected);
  datamunge_free(estimates);
  datamunge_stats_GrayTests_clear(&tests);
  datamunge_free(rows.members);
  datamunge_free(rows.groups);
  return status;
}

/** @brief One observed transition or its aggregate. */
typedef struct StateMove {
  int from;     /**< Source state. */
  int to;       /**< Destination state. */
  size_t count; /**< Number of identical transitions. */
} StateMove;

/** @brief Orders state transitions by source and then destination. */
static int compare_moves(const void* a, const void* b) {
  const StateMove* x = a;
  const StateMove* y = b;
  if (x->from != y->from) return (x->from > y->from) - (x->from < y->from);
  return (x->to > y->to) - (x->to < y->to);
}

datamunge_status datamunge_stats_plot_multistate_diagram(
    const datamunge_stats_MultiStateRecord* records, size_t count, const datamunge_text* states, size_t state_count,
    const datamunge_plot_DiagramPoint* positions, size_t position_count, datamunge_plot_Diagram** out) {
  *out = NULL;
  if (!state_count || state_count != position_count || !states || !positions)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multistate_diagram: one position per state");
  if (count && !records)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multistate_diagram: missing records");
  size_t* start = datamunge_calloc(state_count, sizeof(*start));
  StateMove* moves = allocate(count, sizeof(*moves));
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!start || !moves) {
    status = no_memory();
    goto done;
  }
  size_t n = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_stats_MultiStateRecord r = records[i];
    if (r.from < 0 || r.to < 0 || (size_t)r.from >= state_count || (size_t)r.to >= state_count) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multistate_diagram: state out of range");
      goto done;
    }
    if (r.from != r.to) moves[n++] = (StateMove){r.from, r.to, 1};
    if (r.start == 0) ++start[r.from];
  }
  qsort(moves, n, sizeof(*moves), compare_moves);
  size_t unique = 0, most = 1;
  for (size_t i = 0; i < n;) {
    const size_t begin = i++;
    while (i < n && compare_moves(&moves[begin], &moves[i]) == 0) ++i;
    StateMove edge = moves[begin];
    edge.count = i - begin;
    if (most < edge.count) most = edge.count;
    moves[unique++] = edge;
  }
  status = datamunge_plot_Diagram_create(60, 900, &diagram);
  datamunge_plot_DiagramNodeStyle box = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  box.width = 2.4;
  box.height = .9;
  box.font_size = 16;
  for (size_t s = 0; s < state_count && status == DATAMUNGE_OK; ++s) {
    char id[32], label[64];
    display_format(id, sizeof id, "%zu", s);
    display_format(label, sizeof label, "%zu at start", start[s]);
    status = datamunge_plot_Diagram_node(diagram, datamunge_text_of(id), positions[s], states[s], &box);
    if (status == DATAMUNGE_OK) {
      const datamunge_plot_DiagramPoint at = {positions[s].x, positions[s].y - .75};
      status = datamunge_plot_Diagram_text(diagram, at, datamunge_text_of(label), 12,
          (datamunge_plot_RGB){71, 85, 105, 1});
    }
  }
  for (size_t i = 0; i < unique && status == DATAMUNGE_OK; ++i) {
    const StateMove edge = moves[i];
    char from[32], to[32], label[32];
    display_format(from, sizeof from, "%d", edge.from);
    display_format(to, sizeof to, "%d", edge.to);
    display_format(label, sizeof label, "%zu", edge.count);
    const datamunge_plot_DiagramStroke stroke = {DATAMUNGE_STATS_PLOT_BLUE,
        1.2 + 4 * (double)edge.count / (double)most, true, false};
    status = datamunge_plot_Diagram_edge(diagram, datamunge_text_of(from), datamunge_text_of(to), datamunge_text_of(label),
        &stroke);
  }
done:
  datamunge_free(start);
  datamunge_free(moves);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief One comparable marker value, with a negative weight for a control. */
typedef struct RocCut {
  double score;  /**< Marker value. */
  double weight; /**< Inverse censoring weight for a case. */
  size_t row;    /**< Input row for deterministic ties. */
} RocCut;

/** @brief Orders ROC cutoffs descending, retaining input order for tied scores. */
static int compare_roc_cuts(const void* a, const void* b) {
  const RocCut* x = a;
  const RocCut* y = b;
  if (x->score > y->score) return -1;
  if (x->score < y->score) return 1;
  return (x->row > y->row) - (x->row < y->row);
}

/** @brief Censoring survival immediately before the supplied time. */
static double censoring_before(const datamunge_stats_KaplanMeierEstimate* g, double time) {
  size_t lo = 0, hi = g->n_points;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (g->points[mid].time < time) lo = mid + 1;
    else hi = mid;
  }
  return lo ? g->points[lo - 1].survival : 1;
}

/** @brief Draws the ROC curve at one horizon, returning the AUC for its marker in the second panel. */
static datamunge_status roc_at(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalObservation* observations, datamunge_cvec_f64 marker,
    const datamunge_stats_KaplanMeierEstimate* censoring, double time, size_t index,
    RocCut* cuts, double* fpr, double* tpr, double* auc) {
  size_t count = 0, controls = 0;
  double case_total = 0;
  for (size_t i = 0; i < marker.size; ++i) {
    const datamunge_stats_SurvivalObservation row = observations[i];
    double weight;
    if (row.event && row.time <= time) {
      weight = 1 / censoring_before(censoring, row.time);
      case_total += weight;
    } else if (row.time > time) {
      weight = -1;
      ++controls;
    } else continue;
    const double score = datamunge_cvec_f64_get(marker, i);
    if (isnan(score))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "time_dependent_auc: predictions must be finite");
    cuts[count++] = (RocCut){score, weight, i};
  }
  if (case_total == 0 || controls == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_time_dependent_roc: a horizon has no cases or controls");
  qsort(cuts, count, sizeof(*cuts), compare_roc_cuts);
  double tp = 0, fp = 0;
  fpr[0] = tpr[0] = 0;
  size_t used = 1;
  for (size_t i = 0; i < count;) {
    const double score = cuts[i].score;
    do {
      if (cuts[i].weight < 0) fp += 1;
      else tp += cuts[i].weight;
      ++i;
    } while (i < count && cuts[i].score == score);
    fpr[used] = fp / (double)controls;
    tpr[used++] = tp / case_total;
  }
  const datamunge_cmat_f64 risk = {marker.data, marker.size, 1, marker.stride, 0};
  size_t cases, counted_controls;
  DATAMUNGE_TRY(datamunge_stats_time_dependent_auc(observations, marker.size, risk, &time, 1, auc, &cases, &counted_controls));
  char label[96];
  display_format(label, sizeof label, "t = %g: AUC %.3f", time, *auc);
  return datamunge_plot_line(plot, fpr, used, tpr, used, datamunge_text_of(label), datamunge_plot_class_color(index), 2);
}

datamunge_status datamunge_stats_plot_time_dependent_roc(datamunge_plot_PlotBuilder* roc,
    datamunge_plot_PlotBuilder* curve, const datamunge_stats_SurvivalObservation* observations, size_t count,
    datamunge_cvec_f64 marker, datamunge_cvec_f64 horizons, datamunge_cvec_f64 times) {
  if (!count || marker.size != count || !marker.data || !observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_time_dependent_roc: one marker value per observation");
  if (!horizons.size || horizons.size > 6 || !horizons.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_time_dependent_roc: one to six horizons");
  if (times.size && !times.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_time_dependent_roc: missing evaluation times");
  if (count == SIZE_MAX) return no_memory();
  datamunge_stats_SurvivalObservation* reversed = allocate(count, sizeof(*reversed));
  RocCut* cuts = allocate(count, sizeof(*cuts));
  double* rates = allocate(count + 1, 2 * sizeof(double));
  datamunge_stats_KaplanMeierEstimate g = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!reversed || !cuts || !rates) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < count; ++i)
    reversed[i] = (datamunge_stats_SurvivalObservation){observations[i].time, !observations[i].event};
  status = datamunge_stats_kaplan_meier(reversed, count, &g);
  if (status != DATAMUNGE_OK) goto done;
  const double identity[] = {0, 1};
  status = datamunge_plot_line(roc, identity, 2, identity, 2, (datamunge_text){0}, light, 1);
  double at[6], observed_auc[6];
  for (size_t i = 0; i < horizons.size && status == DATAMUNGE_OK; ++i) {
    at[i] = datamunge_cvec_f64_get(horizons, i);
    status = roc_at(roc, observations, marker, &g, at[i], i, cuts, rates, rates + count + 1, &observed_auc[i]);
  }
  if (status == DATAMUNGE_OK)
    status = survival_titles(roc, datamunge_text_of("Time-dependent ROC"),
        "cumulative cases by t against subjects event-free after t", datamunge_text_of("False-positive rate"),
        "True-positive rate");
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(roc);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.04 + .07 * (double)horizons.size);
  if (status == DATAMUNGE_OK) status = survival_probability_ticks(roc);
  if (status != DATAMUNGE_OK) goto done;

  const size_t n = times.size ? times.size : 40;
  const bool pack = !times.size || times.stride != 1;
  double* values = allocate(n, (pack ? 2 : 1) * sizeof(double));
  size_t* cases = allocate(n, 2 * sizeof(size_t));
  if (!values || !cases) {
    datamunge_free(values);
    datamunge_free(cases);
    status = no_memory();
    goto done;
  }
  const double* grid = times.data;
  if (!times.size) {
    double first = at[0], last = at[0];
    for (size_t i = 1; i < horizons.size; ++i) {
      if (at[i] < first) first = at[i];
      if (at[i] > last) last = at[i];
    }
    datamunge_stats_detail_linspace(first, last, n, values + n);
    grid = values + n;
  } else if (pack) {
    for (size_t i = 0; i < n; ++i) values[n + i] = datamunge_cvec_f64_get(times, i);
    grid = values + n;
  }
  const datamunge_cmat_f64 risk = {marker.data, count, n, marker.stride, 0};
  status = datamunge_stats_time_dependent_auc(observations, count, risk, grid, n, values, cases, cases + n);
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(curve, .5, 0, light, 1);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_line(curve, grid, n, values, n, datamunge_text_of("AUC(t)"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 2);
  datamunge_free(values);
  datamunge_free(cases);
  for (size_t i = 0; i < horizons.size && status == DATAMUNGE_OK; ++i)
    status = datamunge_plot_points(curve, &at[i], 1, &observed_auc[i], 1, (datamunge_text){0},
        datamunge_plot_class_color(i), 5);
  if (status == DATAMUNGE_OK)
    status = survival_titles(curve, datamunge_text_of("AUC over time"), "IPCW estimate; 0.5 is no discrimination",
        datamunge_text_of("Time"), "AUC(t)");
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(curve), .4, 1);
done:
  datamunge_stats_KaplanMeierEstimate_clear(&g);
  datamunge_free(rates);
  datamunge_free(cuts);
  datamunge_free(reversed);
  return status;
}

/** @brief Subject's follow-up and its input-record range in subject order. */
typedef struct EventSubject {
  int id;       /**< Subject identifier. */
  int group;    /**< Group of the first record supplied for this subject. */
  size_t begin; /**< First index in the subject-ordered input. */
  size_t end;   /**< One past the last subject-ordered index. */
  double start; /**< Earliest entry. */
  double stop;  /**< Latest exit. */
  bool censored; /**< Whether the final latest exit in input order is censored. */
} EventSubject;

/** @brief Orders displayed subjects by group and last follow-up, preserving ID order on ties. */
static int compare_subjects(const void* a, const void* b) {
  const EventSubject* x = a;
  const EventSubject* y = b;
  if (x->group != y->group) return (x->group > y->group) - (x->group < y->group);
  if (x->stop < y->stop) return -1;
  if (x->stop > y->stop) return 1;
  if (isnan(x->stop) != isnan(y->stop)) return isnan(x->stop) ? 1 : -1;
  return (x->id > y->id) - (x->id < y->id);
}

/** @brief Draws one event chart, including final censoring marks. */
static datamunge_status event_chart(datamunge_plot_PlotBuilder* plot, const datamunge_stats_CountingRecord* records,
    size_t count, const GroupIndex* by_id, const EventSubject* subjects, size_t shown, size_t n_subjects,
    const RowGroups* rows, const datamunge_text* labels, size_t label_count, double end) {
  double* data = allocate(count, 7 * sizeof(double));
  if (!data) return no_memory();
  double* first = data;
  double* last = first + count;
  double* y = last + count;
  double* event_x = y + count;
  double* event_y = event_x + count;
  double* censor_x = event_y + count;
  double* censor_y = censor_x + count;
  size_t subject = 0, n_censored = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t g = 0; g < rows->count && status == DATAMUNGE_OK; ++g) {
    const int group = rows->groups[g].label;
    size_t n_lines = 0, n_events = 0;
    while (subject < shown && subjects[subject].group == group) {
      const EventSubject* s = &subjects[subject++];
      const double position = (double)subject;
      first[n_lines] = s->start;
      last[n_lines] = s->stop;
      y[n_lines++] = position;
      for (size_t k = s->begin; k < s->end; ++k) {
        const datamunge_stats_CountingRecord record = records[by_id[k].row];
        if (!record.event) continue;
        event_x[n_events] = record.stop;
        event_y[n_events++] = position;
      }
      if (s->censored) {
        censor_x[n_censored] = s->stop;
        censor_y[n_censored++] = position;
      }
    }
    const datamunge_plot_RGB color = datamunge_plot_class_color(g);
    if (n_lines)
      status = datamunge_plot_segments(plot, first, n_lines, y, n_lines, last, n_lines, y, n_lines, transparent(color, .5), 1.2);
    if (status == DATAMUNGE_OK && n_events) {
      char buffer[64];
      datamunge_text label = {0};
      status = row_group_label(rows, g, labels, label_count, "plot_recurrent_events", buffer, sizeof buffer, &label);
      if (status == DATAMUNGE_OK)
        status = datamunge_plot_points(plot, event_x, n_events, event_y, n_events, label, color, 3);
    }
  }
  if (status == DATAMUNGE_OK && n_censored)
    status = datamunge_plot_points(plot, censor_x, n_censored, censor_y, n_censored, (datamunge_text){0},
        transparent((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, .5), 1.5);
  datamunge_free(data);
  DATAMUNGE_TRY(status);
  char subtitle[128];
  display_format(subtitle, sizeof subtitle, "%zu of %zu subjects; dots: events, line: follow-up", shown, n_subjects);
  DATAMUNGE_TRY(survival_titles(plot, datamunge_text_of("Event chart"), subtitle, datamunge_text_of("Time"), "Subject"));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, end));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, (double)shown * (1.08 + .06 * (double)rows->count) + 1);
}

/** @brief Adds group mean cumulative hazards and Poisson-type bands for the recurrence chart. */
static datamunge_status recurrence_curves(datamunge_plot_PlotBuilder* plot, const datamunge_stats_CountingRecord* records,
    size_t count, const RowGroups* rows, const datamunge_text* labels, size_t label_count, double end) {
  if (count == SIZE_MAX) return no_memory();
  datamunge_stats_SurvivalObservation* selected = allocate(count, sizeof(*selected));
  datamunge_stats_NelsonAalenPoint* points = allocate(count, sizeof(*points));
  double* data = allocate(count + 1, 5 * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!selected || !points || !data) {
    status = no_memory();
    goto done;
  }
  double* entry = data;
  double* t = entry + count + 1;
  double* h = t + count + 1;
  double* lo = h + count + 1;
  double* hi = lo + count + 1;
  t[0] = lo[0] = hi[0] = 0;
  double top = 0;
  for (size_t g = 0; g < rows->count && status == DATAMUNGE_OK; ++g) {
    const Group* group = &rows->groups[g];
    for (size_t i = 0; i < group->count; ++i) {
      const datamunge_stats_CountingRecord record = records[grouped_row(rows, group->begin + i)];
      selected[i] = (datamunge_stats_SurvivalObservation){record.stop, record.event};
      entry[i] = record.start;
    }
    datamunge_stats_NelsonAalenOptions options = datamunge_stats_NelsonAalenOptions_init();
    options.entry = entry;
    options.n_entry = group->count;
    size_t n;
    status = datamunge_stats_nelson_aalen(selected, group->count, &options, points, &n);
    if (status != DATAMUNGE_OK) break;
    for (size_t i = 0; i < n; ++i) {
      t[i + 1] = points[i].time;
      h[i] = points[i].cumulative_hazard;
      lo[i + 1] = h[i] < points[i].lower ? h[i] : points[i].lower;
      hi[i + 1] = points[i].upper < h[i] ? h[i] : points[i].upper;
    }
    const datamunge_plot_RGB color = datamunge_plot_class_color(g);
    status = step_ribbon(plot, t, lo, hi, n + 1, end, transparent(color, .15));
    char buffer[64];
    datamunge_text label = {0};
    if (status == DATAMUNGE_OK)
      status = row_group_label(rows, g, labels, label_count, "plot_recurrent_events", buffer, sizeof buffer, &label);
    if (status == DATAMUNGE_OK) status = step_line(plot, t + 1, h, n, true, 0, end, label, color);
    top = score_extent(top, hi, n + 1);
  }
  if (status != DATAMUNGE_OK) goto done;
  status = survival_titles(plot, datamunge_text_of("Mean cumulative function"),
      "expected events per subject by time t; Poisson-type 95% bands", datamunge_text_of("Time"), "Mean number of events");
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(settings, 0, top * (1.08 + .08 * (double)rows->count));
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_x_limits(settings, 0, end);
done:
  datamunge_free(data);
  datamunge_free(points);
  datamunge_free(selected);
  return status;
}

datamunge_status datamunge_stats_plot_recurrent_events(datamunge_plot_PlotBuilder* chart,
    datamunge_plot_PlotBuilder* mcf, const datamunge_stats_CountingRecord* records, size_t count,
    const int* ids, size_t id_count, const int* groups, size_t group_count,
    const datamunge_text* labels, size_t label_count, size_t max_subjects) {
  if (!count || count != id_count || !records || !ids)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_recurrent_events: one id per record");
  RowGroups rows = {0};
  GroupIndex* by_id = NULL;
  EventSubject* subjects = NULL;
  datamunge_status status = row_groups(groups, group_count, count, "plot_recurrent_events", &rows);
  if (status != DATAMUNGE_OK) goto done;
  by_id = allocate(count, sizeof(*by_id));
  const size_t capacity = count < max_subjects ? count : max_subjects;
  subjects = allocate(capacity, sizeof(*subjects));
  if (!by_id || !subjects) {
    status = no_memory();
    goto done;
  }
  double end = 0;
  for (size_t i = 0; i < count; ++i) {
    by_id[i] = (GroupIndex){ids[i], i};
    if (end < records[i].stop) end = records[i].stop;
  }
  qsort(by_id, count, sizeof(*by_id), compare_group);
  size_t n_subjects = 0, shown = 0;
  for (size_t i = 0; i < count;) {
    const size_t begin = i;
    const size_t row = by_id[i].row;
    const int id = by_id[i].label, group = group_count ? groups[row] : 0;
    double first = records[row].start, last = records[row].stop;
    bool censored = false;
    do {
      const datamunge_stats_CountingRecord value = records[by_id[i++].row];
      if (value.start < first) first = value.start;
      if (value.stop >= last) {
        last = value.stop;
        censored = !value.event;
      }
    } while (i < count && by_id[i].label == id);
    if (shown < capacity) subjects[shown++] = (EventSubject){id, group, begin, i, first, last, censored};
    ++n_subjects;
  }
  qsort(subjects, shown, sizeof(*subjects), compare_subjects);
  status = event_chart(chart, records, count, by_id, subjects, shown, n_subjects, &rows, labels, label_count, end);
  if (status == DATAMUNGE_OK) status = recurrence_curves(mcf, records, count, &rows, labels, label_count, end);
done:
  datamunge_free(subjects);
  datamunge_free(by_id);
  datamunge_free(rows.members);
  datamunge_free(rows.groups);
  return status;
}
