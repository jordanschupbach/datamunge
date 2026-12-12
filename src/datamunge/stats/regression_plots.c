/** @file regression_plots.c
 *  @brief Native regression summaries, interval evaluation and plot construction.
 */
#include <datamunge/stats/regression_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/density_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/interval_layers.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/lowess.h>

#include "normality_plots_impl.h"

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief Propagates the first failing status through local cleanup. */
#define TRY(expression) do { status = (expression); if (status != DATAMUNGE_OK) goto done; } while (0)
/** @brief View of a NUL-terminated string. */
#define TEXT(value) datamunge_text_of(value)
/** @brief Reads a possibly strided vector element. */
#define AT(view, index) datamunge_cvec_f64_get(view, index)
/** @brief Borrows a packed numeric column. */
#define VIEW(data, count) datamunge_cvec_f64_of(data, count)

/** @brief Scatter point fill. */
static const datamunge_plot_RGB point = {37, 99, 235, 0.65};
/** @brief LOWESS and fitted residual density color. */
static const datamunge_plot_RGB smooth = {220, 38, 38, 1};
/** @brief Guide line and mean-only baseline color. */
static const datamunge_plot_RGB reference = {107, 114, 128, 1};

/** @brief Reports allocation failure with the regression diagnostics context. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "regression diagnostics: out of memory");
}

/** @brief Reports a workspace larger than addressable memory. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "regression diagnostics: workspace exceeds storage capacity");
}

/** @brief Checks a typed allocation's total byte span. */
static bool fits(size_t count, size_t bytes) {
  return count <= (size_t)PTRDIFF_MAX / bytes;
}

/** @brief Checks pair shapes and storage before reading either array. */
static datamunge_status check_pair(datamunge_cvec_f64 a, datamunge_cvec_f64 b, const char* who) {
  if (a.size != b.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: lengths differ", who);
  if (a.size && (!a.data || !b.data)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing data", who);
  return DATAMUNGE_OK;
}

/** @brief Copies finite pairs into one allocation with a separate column for each variable. */
static datamunge_status finite_pairs(datamunge_cvec_f64 a, datamunge_cvec_f64 b, const char* who,
    double** first, double** second, size_t* count) {
  datamunge_status status = check_pair(a, b, who);
  if (status != DATAMUNGE_OK) return status;
  if (!fits(a.size, 2 * sizeof(double))) return too_large();
  *count = 0;
  if (a.size) {
    *first = datamunge_alloc(2 * a.size * sizeof(double));
    if (!*first) return no_memory();
    *second = *first + a.size;
    for (size_t i = 0; i < a.size; ++i) {
      const double x = AT(a, i), y = AT(b, i);
      if (!isfinite(x) || !isfinite(y)) continue;
      (*first)[*count] = x;
      (*second)[(*count)++] = y;
    }
  }
  if (!*count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: no finite pairs", who);
  return DATAMUNGE_OK;
}

/** @brief Joins texts without requiring NUL-terminated byte strings. */
static datamunge_text buffer_view(const datamunge_text_buffer* buffer) {
  return datamunge_text_n(buffer->data, buffer->size);
}

/** @brief Returns the configured label unless it is empty. */
static datamunge_text default_text(datamunge_text label, const char* fallback) {
  return label.size ? label : TEXT(fallback);
}

/** @brief Assigns a title and two axis labels, stopping at the first builder error. */
static datamunge_status labels(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    datamunge_text x, datamunge_text y) {
  datamunge_status status;
  TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y));
done:
  return status;
}

/** @brief Formats a subtitle with nearest rounding, as the C++ format strings did.
 *  @param plot Destination.
 *  @param format Locale-independent printf format.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder status. */
static datamunge_status set_caption(datamunge_plot_PlotBuilder* plot, const char* format, ...) {
  char caption[680];
  va_list args;
  va_start(args, format);
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int written = datamunge_text_vsnprintf(caption, sizeof(caption), format, args);
  if (restore) fesetround(rounding);
  va_end(args);
  if (written < 0) return no_memory();
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, TEXT(caption));
}

/** @brief Sets both limits to the same interval. */
static datamunge_status limits(datamunge_plot_PlotBuilder* plot, double lo, double hi) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  datamunge_status status = datamunge_plot_PlotSettings_set_x_limits(settings, lo, hi);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_plot_PlotSettings_set_y_limits(settings, lo, hi);
}

/** @brief Accumulates the extrema of a nonempty array using first minimum and last maximum. */
static void data_range(const double* data, size_t count, double* lo, double* hi) {
  *lo = *hi = data[0];
  for (size_t i = 1; i < count; ++i) {
    if (data[i] < *lo) *lo = data[i];
    if (!(data[i] < *hi)) *hi = data[i];
  }
}

/** @brief Draws default LOWESS on a packed sample when there are enough distinct predictors. */
static datamunge_status add_smooth(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n) {
  if (n < 3) return DATAMUNGE_OK;
  double lo, hi;
  data_range(x, n, &lo, &hi);
  if (!(hi > lo)) return DATAMUNGE_OK;
  double* work = datamunge_alloc(2 * n * sizeof(double));
  if (!work) return no_memory();
  datamunge_status status = datamunge_stats_lowess(x, y, n, 2.0 / 3, 3, -1, work, work + n);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_line(plot, work, n, work + n, n, TEXT("lowess"), smooth, 2.0);
  datamunge_free(work);
  return status;
}

datamunge_stats_RegressionPlotOptions datamunge_stats_RegressionPlotOptions_default(void) {
  return (datamunge_stats_RegressionPlotOptions){.series_label = TEXT("predictions"), .smooth = true, .summary = true};
}

datamunge_status datamunge_stats_regression_summary(datamunge_cvec_f64 observed,
    datamunge_cvec_f64 predicted, datamunge_stats_RegressionSummary* out) {
  const datamunge_status status = check_pair(observed, predicted, "regression_summary");
  if (status != DATAMUNGE_OK) return status;
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_summary: missing output");
  datamunge_stats_RegressionSummary result = {0};
  double sum = 0;
  for (size_t i = 0; i < observed.size; ++i) {
    const double o = AT(observed, i), p = AT(predicted, i);
    if (isfinite(o) && isfinite(p)) {
      sum += o;
      ++result.n;
    }
  }
  if (!result.n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_summary: no finite pairs");
  const double n = (double)result.n, mean = sum / n;
  double sse = 0, sst = 0;
  for (size_t i = 0; i < observed.size; ++i) {
    const double o = AT(observed, i), p = AT(predicted, i);
    if (!isfinite(o) || !isfinite(p)) continue;
    const double r = o - p;
    sse += r * r;
    sst += (o - mean) * (o - mean);
    result.mae += fabs(r) / n;
    result.bias += r / n;
  }
  result.rmse = sqrt(sse / n);
  result.r2 = sst > 0 ? 1 - sse / sst : 0;
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_predicted_vs_actual(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted,
    const datamunge_stats_RegressionPlotOptions* options) {
  const datamunge_stats_RegressionPlotOptions opts = options ? *options : datamunge_stats_RegressionPlotOptions_default();
  double *o = NULL, *p = NULL;
  size_t n = 0;
  datamunge_status status;
  TRY(finite_pairs(observed, predicted, "plot_predicted_vs_actual", &o, &p, &n));
  TRY(datamunge_plot_points(plot, o, n, p, n, opts.series_label, point, 4.0));
  double olo, ohi, plo, phi;
  data_range(o, n, &olo, &ohi);
  data_range(p, n, &plo, &phi);
  double lo = plo < olo ? plo : olo, hi = ohi < phi ? phi : ohi;
  if (!(hi > lo)) {
    lo -= .5;
    hi += .5;
  }
  const double pad = .04 * (hi - lo);
  const double line[] = {lo - pad, hi + pad};
  TRY(datamunge_plot_line(plot, line, 2, line, 2, TEXT(NULL), reference, 1.2));
  TRY(limits(plot, line[0], line[1]));
  TRY(labels(plot, default_text(opts.title, "Predicted vs Actual"), default_text(opts.x_label, "Actual"),
      default_text(opts.y_label, "Predicted")));
  if (opts.summary) {
    datamunge_stats_RegressionSummary result;
    char rmse[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    TRY(datamunge_stats_regression_summary(VIEW(o, n), VIEW(p, n), &result));
    datamunge_plot_format_value(result.rmse, 4, rmse, sizeof(rmse));
    TRY(set_caption(plot, "R² = %.3f, RMSE = %s", result.r2, rmse));
  }
done:
  datamunge_free(o);
  return status;
}

datamunge_status datamunge_stats_plot_residuals_vs_fitted(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted,
    const datamunge_stats_RegressionPlotOptions* options) {
  const datamunge_stats_RegressionPlotOptions opts = options ? *options : datamunge_stats_RegressionPlotOptions_default();
  double *r = NULL, *p = NULL;
  size_t n = 0;
  datamunge_status status;
  TRY(finite_pairs(observed, predicted, "plot_residuals_vs_fitted", &r, &p, &n));
  for (size_t i = 0; i < n; ++i) r[i] -= p[i];
  datamunge_text name = opts.series_label;
  if (name.size == 11 && name.data && memcmp(name.data, "predictions", 11) == 0) name = TEXT("residuals");
  TRY(datamunge_plot_points(plot, p, n, r, n, name, point, 4.0));
  if (opts.smooth) TRY(add_smooth(plot, p, r, n));
  TRY(datamunge_plot_abline(plot, 0, 0, reference, 1.0));
  TRY(labels(plot, default_text(opts.title, "Residuals vs Fitted"), default_text(opts.x_label, "Fitted values"),
      default_text(opts.y_label, "Residuals")));
done:
  datamunge_free(r);
  return status;
}

datamunge_status datamunge_stats_plot_residuals_vs_predictor(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 predictor, datamunge_cvec_f64 residuals, datamunge_text name) {
  if (name.size && !name.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residuals_vs_predictor: missing name");
  double *x = NULL, *r = NULL;
  size_t n = 0;
  datamunge_text_buffer title = {0};
  datamunge_status status;
  TRY(finite_pairs(predictor, residuals, "plot_residuals_vs_predictor", &x, &r, &n));
  if (n < 3) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residuals_vs_predictor: need at least three finite pairs");
    goto done;
  }
  TRY(datamunge_plot_points(plot, x, n, r, n, TEXT("residuals"), point, 3.5));
  TRY(add_smooth(plot, x, r, n));
  TRY(datamunge_plot_abline(plot, 0, 0, reference, 1.0));
  datamunge_text_append(&title, TEXT("Residuals vs "));
  datamunge_text_append(&title, name);
  if (title.failed) { status = no_memory(); goto done; }
  TRY(labels(plot, buffer_view(&title), name, TEXT("Residual")));
done:
  datamunge_text_buffer_free(&title);
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_stats_residuals_by_predictor_shape(size_t count, size_t name_count,
    size_t requested_columns, size_t* rows, size_t* columns, int* width, int* height) {
  if (!count || count != name_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residuals_by_predictor: one name per predictor");
  if (!rows || !columns || !width || !height)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residuals_by_predictor: missing output");
  const size_t n_columns = requested_columns == 0 ? 1 : (requested_columns > count ? count : requested_columns);
  const size_t n_rows = count / n_columns + (count % n_columns != 0);
  if (n_columns > INT_MAX / 380 || n_rows > INT_MAX / 320) return too_large();
  *rows = n_rows;
  *columns = n_columns;
  *width = (int)(380 * n_columns);
  *height = (int)(320 * n_rows);
  return DATAMUNGE_OK;
}

/** @brief Ascending double ordering for NaN-free samples. */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Interpolates a type-7 quantile on a sorted sample. */
static double quantile(const double* sample, size_t count, double p) {
  const double h = p * ((double)count - 1);
  const size_t k = (size_t)h;
  return k + 1 < count ? sample[k] + (h - (double)k) * (sample[k + 1] - sample[k]) : sample[count - 1];
}

datamunge_status datamunge_stats_plot_residual_distribution(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 residuals, size_t bins) {
  if (residuals.size && !residuals.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residual_distribution: missing data");
  if (!fits(residuals.size, 2 * sizeof(double))) return too_large();
  double* workspace = datamunge_alloc(2 * residuals.size * sizeof(double));
  if (!workspace) return no_memory();
  double* sorted = workspace + residuals.size;
  double* frequency = NULL;
  double sum = 0;
  size_t count = 0;
  datamunge_status status;
  for (size_t i = 0; i < residuals.size; ++i) {
    const double value = AT(residuals, i);
    if (!isfinite(value)) continue;
    sum += value;
    sorted[count] = workspace[count] = value;
    ++count;
  }
  if (count < 2) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residual_distribution: need at least two finite residuals");
    goto done;
  }
  const double n = (double)count, mean = sum / n;
  double m2 = 0, m3 = 0, m4 = 0;
  for (size_t i = 0; i < count; ++i) {
    const double d = workspace[i] - mean;
    m2 += d * d / n;
    m3 += d * d * d / n;
    m4 += d * d * d * d / n;
  }
  const double sd = sqrt(m2 * n / (n - 1));
  qsort(sorted, count, sizeof(double), ascending);
  const double lo = sorted[0], hi = sorted[count - 1];
  if (!bins) {
    const double w = 2 * (quantile(sorted, count, .75) - quantile(sorted, count, .25)) * cbrt(1.0 / n);
    const double suggested = w > 0 && hi > lo ? ceil((hi - lo) / w) : 10;
    bins = (size_t)fmin(60, fmax(5, suggested));
  }
  if (!fits(bins, sizeof(double))) { status = too_large(); goto done; }
  const double width = hi > lo ? (hi - lo) / (double)bins : 1.0;
  frequency = datamunge_calloc(bins, sizeof(double));
  if (!frequency) { status = no_memory(); goto done; }
  for (size_t i = 0; i < count; ++i) {
    const double position = width > 0 ? (workspace[i] - lo) / width : (workspace[i] == lo ? 0 : INFINITY);
    const size_t bin = isnan(position) || position >= (double)(bins - 1) ? bins - 1 : (size_t)position;
    frequency[bin] += 1;
  }
  for (size_t b = 0; b < bins; ++b) {
    if (frequency[b] <= 0) continue;
    const double l = lo + width * (double)b, top = frequency[b] / (n * width);
    const double x[] = {l, l + width, l + width, l}, y[] = {0, 0, top, top};
    TRY(datamunge_plot_polygon(plot, x, 4, y, 4, (datamunge_plot_RGB){147, 197, 253, 0.8}, true));
  }
  double grid[201], kde[201], normal[201];
  const double gl = lo - .15 * (hi - lo + sd), gh = hi + .15 * (hi - lo + sd);
  for (size_t k = 0; k <= 200; ++k) grid[k] = gl + (gh - gl) * (double)k / 200.0;
  TRY(datamunge_plot_kernel_density(VIEW(workspace, count), VIEW(grid, 201), 0, kde));
  const double pi = 0x1.921fb54442d18p+1;
  for (size_t k = 0; k <= 200; ++k)
    normal[k] = exp(-.5 * (grid[k] - mean) * (grid[k] - mean) / (sd * sd)) / (sd * sqrt(2 * pi));
  TRY(datamunge_plot_line(plot, grid, 201, kde, 201, TEXT("kernel density"), (datamunge_plot_RGB){37, 99, 235, 1}, 2));
  TRY(datamunge_plot_line(plot, grid, 201, normal, 201, TEXT("normal fit"), smooth, 2));
  TRY(labels(plot, TEXT("Residual distribution"), TEXT("Residual"), TEXT("Density")));
  TRY(set_caption(plot, "skewness %.2f, excess kurtosis %.2f",
      m2 > 0 ? m3 / pow(m2, 1.5) : 0, m2 > 0 ? m4 / (m2 * m2) - 3 : 0));
done:
  datamunge_free(frequency);
  datamunge_free(workspace);
  return status;
}

void datamunge_stats_RecCurve_clear(datamunge_stats_RecCurve* curve) {
  if (!curve) return;
  datamunge_free(curve->tolerance);
  *curve = (datamunge_stats_RecCurve){0};
}

datamunge_status datamunge_stats_rec_curve(datamunge_cvec_f64 observed,
    datamunge_cvec_f64 predicted, bool squared, datamunge_stats_RecCurve* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rec_curve: missing output");
  datamunge_status status = check_pair(observed, predicted, "rec_curve");
  if (status != DATAMUNGE_OK) return status;
  if (!fits(observed.size, sizeof(double))) return too_large();
  double* errors = datamunge_alloc(observed.size * sizeof(double));
  if (!errors) return no_memory();
  size_t count = 0;
  for (size_t i = 0; i < observed.size; ++i) {
    const double o = AT(observed, i), p = AT(predicted, i);
    if (!isfinite(o) || !isfinite(p)) continue;
    const double delta = o - p;
    errors[count++] = squared ? delta * delta : fabs(delta);
  }
  if (!count) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rec_curve: no finite pairs");
    goto done;
  }
  diagnostic_sort(errors, count);
  size_t points = 1;
  for (size_t i = 0; i < count; ++i)
    if (errors[i] && (i == 0 || errors[i] != errors[i - 1])) ++points;
  if (!fits(points, 2 * sizeof(double))) { status = too_large(); goto done; }
  double* tolerance = datamunge_alloc(2 * points * sizeof(double));
  if (!tolerance) { status = no_memory(); goto done; }
  double* accuracy = tolerance + points;
  tolerance[0] = accuracy[0] = 0;
  size_t next = 1;
  for (size_t i = 0; i < count; ++i) {
    if (i + 1 < count && errors[i] == errors[i + 1]) continue;
    const double share = (double)(i + 1) / (double)count;
    if (errors[i] == 0) accuracy[0] = share;
    else {
      tolerance[next] = errors[i];
      accuracy[next++] = share;
    }
  }
  double area = 0;
  for (size_t i = 1; i < points; ++i)
    area += (tolerance[i] - tolerance[i - 1]) * (1 - accuracy[i - 1]);
  *out = (datamunge_stats_RecCurve){tolerance, accuracy, points, area};
done:
  datamunge_free(errors);
  return status;
}

/** @brief Adds one labeled step curve, including the area in its manual legend row. */
static datamunge_status draw_rec(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 observed,
    datamunge_cvec_f64 predicted, datamunge_text name, datamunge_plot_RGB color, double width) {
  datamunge_stats_RecCurve curve = {0};
  datamunge_text_buffer label = {0};
  double* coordinates = NULL;
  datamunge_status status;
  TRY(datamunge_stats_rec_curve(observed, predicted, false, &curve));
  const size_t n = 2 * curve.count - 1;
  if (!fits(n, 2 * sizeof(double))) { status = too_large(); goto done; }
  coordinates = datamunge_alloc(2 * n * sizeof(double));
  if (!coordinates) { status = no_memory(); goto done; }
  double* y = coordinates + n;
  coordinates[0] = curve.tolerance[0];
  y[0] = curve.accuracy[0];
  for (size_t k = 1; k < curve.count; ++k) {
    coordinates[2 * k - 1] = coordinates[2 * k] = curve.tolerance[k];
    y[2 * k - 1] = curve.accuracy[k - 1];
    y[2 * k] = curve.accuracy[k];
  }
  TRY(datamunge_plot_line(plot, coordinates, n, y, n, TEXT(NULL), color, width));
  char area[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(curve.area_over, 4, area, sizeof(area));
  datamunge_text_append(&label, name);
  datamunge_text_append(&label, TEXT(": AOC "));
  datamunge_text_append(&label, TEXT(area));
  if (label.failed) { status = no_memory(); goto done; }
  const datamunge_text row = buffer_view(&label);
  TRY(datamunge_plot_legend(plot, &row, 1, &color, 1));
done:
  datamunge_text_buffer_free(&label);
  datamunge_free(coordinates);
  datamunge_stats_RecCurve_clear(&curve);
  return status;
}

datamunge_status datamunge_stats_plot_rec(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 observed,
    const datamunge_cvec_f64* predictions, size_t count, const datamunge_text* names, size_t name_count, bool baseline) {
  if (name_count && (name_count != count || !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rec: one name per model");
  if ((count && !predictions) || (observed.size && !observed.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rec: missing data");
  datamunge_status status;
  TRY(labels(plot, TEXT("Regression error characteristic"), TEXT("Absolute error tolerance"), TEXT("Share within tolerance")));
  for (size_t m = 0; m < count; ++m) {
    char number[3 * sizeof(size_t) + 1];
    if (!name_count) datamunge_text_snprintf(number, sizeof(number), "%zu", m + 1);
    const datamunge_text name = name_count ? names[m] : TEXT(number);
    if (name.size && !name.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rec: missing model name");
    TRY(draw_rec(plot, observed, predictions[m], name, datamunge_plot_class_color(m), 2.0));
  }
  if (baseline) {
    double sum = 0;
    size_t n = 0;
    for (size_t i = 0; i < observed.size; ++i) {
      const double value = AT(observed, i);
      if (isfinite(value)) {
        sum += value;
        ++n;
      }
    }
    const double mean = n ? sum / (double)n : NAN;
    const datamunge_cvec_f64 constant = {&mean, observed.size, 0};
    TRY(draw_rec(plot, observed, constant, TEXT("mean only"), reference, 1.4));
  }
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, 1.02));
done:
  return status;
}

/** @brief Wilson 95% bounds of a binomial proportion. */
static void wilson95(double k, double n, double* lower, double* upper) {
  const double z = 1.959963984540054, p = k / n, z2 = z * z;
  const double c = (p + z2 / (2 * n)) / (1 + z2 / n);
  const double h = z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
  *lower = fmax(0, c - h);
  *upper = fmin(1, c + h);
}

void datamunge_stats_CoverageCurve_clear(datamunge_stats_CoverageCurve* curve) {
  if (!curve) return;
  datamunge_free(curve->nominal);
  *curve = (datamunge_stats_CoverageCurve){0};
}

datamunge_status datamunge_stats_coverage_curve(datamunge_cvec_f64 observed,
    datamunge_stats_IntervalAtLevel intervals, void* context, datamunge_cvec_f64 levels,
    datamunge_stats_CoverageCurve* out) {
  static const double defaults[] = {.5, .6, .7, .8, .9, .95, .99};
  if (!out || !intervals || (observed.size && !observed.data) || (levels.size && !levels.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coverage_curve: missing data, callback or output");
  if (!levels.size) levels = VIEW(defaults, sizeof(defaults) / sizeof(defaults[0]));
  const size_t count = levels.size;
  if (!fits(count, 5 * sizeof(double))) return too_large();
  double* work = datamunge_alloc(5 * count * sizeof(double));
  if (!work) return no_memory();
  datamunge_stats_CoverageCurve curve = {work, work + count, work + 2 * count, work + 3 * count, work + 4 * count, count};
  datamunge_status status;
  for (size_t k = 0; k < count; ++k) {
    const double level = AT(levels, k);
    if (!(level > 0 && level < 1)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coverage_curve: levels must lie in (0, 1)");
      goto done;
    }
    datamunge_cvec_f64 lower = {0}, upper = {0};
    TRY(intervals(context, level, &lower, &upper));
    if (lower.size != observed.size || upper.size != observed.size || (observed.size && (!lower.data || !upper.data))) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coverage_curve: one bound per observation");
      goto done;
    }
    double inside = 0, n = 0, width = 0;
    for (size_t i = 0; i < observed.size; ++i) {
      const double o = AT(observed, i), a = AT(lower, i), b = AT(upper, i);
      if (!isfinite(o) || !isfinite(a) || !isfinite(b)) continue;
      n += 1;
      width += b - a;
      inside += o >= a && o <= b;
    }
    if (n == 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coverage_curve: no finite intervals");
      goto done;
    }
    curve.nominal[k] = level;
    curve.observed[k] = inside / n;
    wilson95(inside, n, &curve.lower[k], &curve.upper[k]);
    curve.mean_width[k] = width / n;
  }
  *out = curve;
  return DATAMUNGE_OK;
done:
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_stats_normal_intervals(datamunge_cvec_f64 mean, datamunge_cvec_f64 sd,
    double level, datamunge_vec_f64 lower, datamunge_vec_f64 upper) {
  datamunge_status status = check_pair(mean, sd, "normal_intervals");
  if (status != DATAMUNGE_OK) return status;
  if (lower.size != mean.size || upper.size != mean.size || (mean.size && (!lower.data || !upper.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_intervals: one bound per observation");
  double z;
  status = datamunge_random_normal_quantile(.5 + level / 2, 0, 1, &z);
  if (status != DATAMUNGE_OK) return status;
  for (size_t i = 0; i < mean.size; ++i) {
    const double m = AT(mean, i), s = AT(sd, i);
    *datamunge_vec_f64_at(lower, i) = m - z * s;
    *datamunge_vec_f64_at(upper, i) = m + z * s;
  }
  return DATAMUNGE_OK;
}

/** @brief Packs strided vectors for plotting, borrowing vectors already contiguous.
 *  The caller frees *owned, which can remain NULL on success. */
static datamunge_status pack(const datamunge_cvec_f64* views, size_t count, const double** arrays, double** owned) {
  size_t size = 0;
  for (size_t i = 0; i < count; ++i) {
    if (views[i].size && !views[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression diagnostics: missing plot data");
    if (views[i].stride == 1) continue;
    if (views[i].size > (size_t)PTRDIFF_MAX / sizeof(double) - size) return too_large();
    size += views[i].size;
  }
  if (size) {
    *owned = datamunge_alloc(size * sizeof(double));
    if (!*owned) return no_memory();
  }
  double* next = *owned;
  for (size_t i = 0; i < count; ++i) {
    arrays[i] = views[i].data;
    if (views[i].stride == 1 || !views[i].size) continue;
    arrays[i] = next;
    for (size_t k = 0; k < views[i].size; ++k) *next++ = AT(views[i], k);
  }
  return DATAMUNGE_OK;
}

/** @brief Draws the bars, line, markers and legend for one coverage curve. */
static datamunge_status draw_coverage(datamunge_plot_PlotBuilder* plot, const datamunge_stats_CoverageView* curve,
    datamunge_text label, datamunge_plot_RGB color) {
  const datamunge_cvec_f64 views[] = {curve->nominal, curve->observed, curve->lower, curve->upper};
  const double* data[4];
  double* owned = NULL;
  datamunge_status status;
  TRY(pack(views, 4, data, &owned));
  const size_t n = curve->nominal.size, ny = curve->observed.size;
  TRY(datamunge_plot_error_bars(plot, data[0], n, data[2], curve->lower.size, data[3], curve->upper.size, .008, color, 1));
  TRY(datamunge_plot_line(plot, data[0], n, data[1], ny, TEXT(NULL), color, 2));
  TRY(datamunge_plot_points(plot, data[0], n, data[1], ny, TEXT(NULL), color, 4));
  TRY(datamunge_plot_legend(plot, &label, 1, &color, 1));
done:
  datamunge_free(owned);
  return status;
}

datamunge_status datamunge_stats_plot_coverage(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoverageView* curves, size_t count, const datamunge_text* names, size_t name_count) {
  if (name_count && (name_count != count || !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coverage: one name per curve");
  if (count && !curves) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coverage: missing curves");
  double lo = 1;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_stats_CoverageView* curve = &curves[i];
    if (curve->nominal.size && (curve->lower.size < curve->nominal.size || !curve->nominal.data || !curve->lower.data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "error bars: one interval per row");
    for (size_t k = 0; k < curve->nominal.size; ++k) {
      const double nominal = AT(curve->nominal, k), lower = AT(curve->lower, k);
      if (nominal < lo) lo = nominal;
      if (lower < lo) lo = lower;
    }
  }
  lo = fmax(0, floor(lo * 10 - .5) / 10);
  const double diagonal[] = {lo, 1};
  datamunge_status status;
  TRY(labels(plot, TEXT("Prediction-interval coverage"), TEXT("Nominal coverage"), TEXT("Observed coverage")));
  TRY(datamunge_plot_line(plot, diagonal, 2, diagonal, 2, TEXT(NULL), reference, 1.2));
  for (size_t i = 0; i < count; ++i) {
    char number[3 * sizeof(size_t) + 1];
    if (!name_count) datamunge_text_snprintf(number, sizeof(number), "%zu", i + 1);
    const datamunge_text name = name_count ? names[i] : TEXT(number);
    if (name.size && !name.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coverage: missing curve name");
    TRY(draw_coverage(plot, &curves[i], name, datamunge_plot_class_color(i)));
  }
  TRY(limits(plot, lo, 1));
done:
  return status;
}

datamunge_status datamunge_stats_plot_prediction_intervals(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper) {
  const size_t n = observed.size;
  if (!n || predicted.size != n || lower.size != n || upper.size != n ||
      !observed.data || !predicted.data || !lower.data || !upper.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "plot_prediction_intervals: four nonempty vectors of equal length required");
  if (!fits(n, 8 * sizeof(double)) || !fits(n, sizeof(size_t))) return too_large();
  size_t* order = datamunge_alloc(n * sizeof(size_t));
  double* rank = datamunge_alloc(8 * n * sizeof(double));
  datamunge_status status;
  if (!order || !rank) { status = no_memory(); goto done; }
  TRY(datamunge_plot_interval_order(predicted, true, order));
  double *lo = rank + n, *hi = lo + n, *fit = hi + n;
  double *ix = fit + n, *iy = ix + n, *ox = iy + n, *oy = ox + n;
  size_t inside = 0, outside = 0;
  for (size_t k = 0; k < n; ++k) {
    const size_t i = order[k];
    rank[k] = (double)(k + 1);
    lo[k] = AT(lower, i);
    hi[k] = AT(upper, i);
    fit[k] = AT(predicted, i);
    const double value = AT(observed, i);
    if (value >= lo[k] && value <= hi[k]) {
      ix[inside] = rank[k];
      iy[inside++] = value;
    } else {
      ox[outside] = rank[k];
      oy[outside++] = value;
    }
  }
  TRY(datamunge_plot_segments(plot, rank, n, lo, n, rank, n, hi, n,
      (datamunge_plot_RGB){147, 197, 253, 1}, n > 120 ? 1.0 : 2.0));
  TRY(datamunge_plot_line(plot, rank, n, fit, n, TEXT(NULL), (datamunge_plot_RGB){30, 64, 175, 1}, 1.5));
  if (inside)
    TRY(datamunge_plot_points(plot, ix, inside, iy, inside, TEXT("inside"), (datamunge_plot_RGB){17, 24, 39, 1}, 3.0));
  if (outside)
    TRY(datamunge_plot_points(plot, ox, outside, oy, outside, TEXT("outside"), smooth, 4.5));
  TRY(labels(plot, TEXT("Prediction intervals"), TEXT("Observations ordered by prediction"), TEXT("Response")));
  TRY(set_caption(plot, "%zu of %zu inside (%.1f%%)", inside, n, 100.0 * (double)inside / (double)n));
done:
  datamunge_free(rank);
  datamunge_free(order);
  return status;
}

/** @brief Tests whether a bound pair is jointly omitted or matches the fit grid. */
static bool valid_band(datamunge_cvec_f64 lower, datamunge_cvec_f64 upper, size_t n) {
  return lower.size == upper.size && (lower.size == 0 || lower.size == n);
}

/** @brief Returns the upper-bound index, clamped to an interior segment's right index. */
static size_t right_index(const double* grid, size_t n, double value) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (value < grid[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo < 1 ? 1 : (lo >= n ? n - 1 : lo);
}

/** @brief Counts observations covered by the piecewise linear prediction band. */
static datamunge_status band_caption(datamunge_plot_PlotBuilder* plot, const double* x, const double* y,
    size_t n, const double* grid, const double* lower, const double* upper, size_t g) {
  size_t inside = 0, used = 0;
  for (size_t i = 0; i < n; ++i) {
    if (x[i] < grid[0] || x[i] > grid[g - 1] || !isfinite(y[i])) continue;
    const size_t k = right_index(grid, g, x[i]);
    const double t = (x[i] - grid[k - 1]) / (grid[k] - grid[k - 1]);
    const double lo = lower[k - 1] + t * (lower[k] - lower[k - 1]);
    const double hi = upper[k - 1] + t * (upper[k] - upper[k - 1]);
    ++used;
    inside += y[i] >= lo && y[i] <= hi;
  }
  return set_caption(plot, "%zu of %zu observations inside the prediction band", inside, used);
}

datamunge_status datamunge_stats_plot_fit_bands(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, const datamunge_stats_FitBands* bands, datamunge_text x_name, datamunge_text y_name) {
  if (x.size != y.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fit_bands: x and y differ in length");
  if (!bands || bands->x.size < 2 || bands->fit.size != bands->x.size || !bands->x.data || !bands->fit.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fit_bands: need a fit on at least two grid points");
  const size_t g = bands->x.size;
  for (size_t k = 1; k < g; ++k)
    if (!(AT(bands->x, k) > AT(bands->x, k - 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fit_bands: grid must increase");
  if (!valid_band(bands->prediction_lower, bands->prediction_upper, g) ||
      !valid_band(bands->confidence_lower, bands->confidence_upper, g))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fit_bands: band length differs from grid");
  const datamunge_cvec_f64 views[] = {
      x, y, bands->x, bands->fit, bands->prediction_lower, bands->prediction_upper,
      bands->confidence_lower, bands->confidence_upper};
  const double* data[8];
  double* owned = NULL;
  datamunge_status status;
  TRY(pack(views, 8, data, &owned));
  const double *grid = data[2], *fit = data[3], *lo = data[4], *hi = data[5];
  const bool pred = bands->prediction_lower.size != 0, conf = bands->confidence_lower.size != 0;
  datamunge_text legend[3];
  datamunge_plot_RGB colors[3];
  size_t n_legend = 0;
  if (pred) {
    TRY(datamunge_plot_ribbon(plot, grid, g, lo, g, hi, g, (datamunge_plot_RGB){191, 219, 254, .6}));
    legend[n_legend] = TEXT("prediction band");
    colors[n_legend++] = (datamunge_plot_RGB){191, 219, 254, 1};
  }
  if (conf) {
    TRY(datamunge_plot_ribbon(plot, grid, g, data[6], g, data[7], g, (datamunge_plot_RGB){59, 130, 246, .45}));
    legend[n_legend] = TEXT("confidence band");
    colors[n_legend++] = (datamunge_plot_RGB){59, 130, 246, 1};
  }
  TRY(datamunge_plot_points(plot, data[0], x.size, data[1], y.size, TEXT(NULL), (datamunge_plot_RGB){17, 24, 39, .75}, 3.5));
  const datamunge_plot_RGB color = {30, 64, 175, 1};
  TRY(datamunge_plot_line(plot, grid, g, fit, g, TEXT(NULL), color, 2.5));
  legend[n_legend] = TEXT("fit");
  colors[n_legend++] = color;
  TRY(datamunge_plot_legend(plot, legend, n_legend, colors, n_legend));
  TRY(labels(plot, TEXT("Fitted curve"), x_name, y_name));
  if (pred) TRY(band_caption(plot, data[0], data[1], x.size, grid, lo, hi, g));
done:
  datamunge_free(owned);
  return status;
}

datamunge_status datamunge_stats_plot_fitted_surface(datamunge_plot_PlotBuilder* plot, datamunge_stats_SurfaceFit fit,
    void* context, const double box[4], datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 z,
    size_t resolution) {
  if (x.size != y.size || x.size != z.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fitted_surface: lengths differ");
  if (!box || !(box[1] > box[0] && box[3] > box[2]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fitted_surface: box must be increasing");
  if (!fit || (x.size && (!x.data || !y.data || !z.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fitted_surface: missing callback or data");
  const size_t n = resolution > 4 ? resolution : 4, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n > max - 2 || n > max / (n + 2) || x.size > max - n * (n + 2) ||
      !fits(n, sizeof(datamunge_cvec_f64)) || !fits(x.size, sizeof(datamunge_plot_RGB))) return too_large();
  double* workspace = datamunge_alloc((n * (n + 2) + x.size) * sizeof(double));
  datamunge_cvec_f64* rows = datamunge_alloc(n * sizeof(*rows));
  datamunge_plot_RGB* fill = NULL;
  double *ticks = NULL, *levels = NULL, *owned = NULL;
  datamunge_status status;
  if (!workspace || !rows) { status = no_memory(); goto done; }
  double *gx = workspace, *gy = gx + n, *all = gy + n;
  for (size_t k = 0; k < n; ++k) {
    gx[k] = box[0] + (box[1] - box[0]) * (double)k / (double)(n - 1);
    gy[k] = box[2] + (box[3] - box[2]) * (double)k / (double)(n - 1);
  }
  for (size_t i = 0; i < n; ++i) {
    double* row = all + i * n;
    rows[i] = VIEW(row, n);
    for (size_t j = 0; j < n; ++j) TRY(fit(context, gx[i], gy[j], &row[j]));
  }
  for (size_t i = 0; i < z.size; ++i) all[n * n + i] = AT(z, i);
  double lo, hi;
  datamunge_plot_ColorScale_fit_range(all, n * n + z.size, &lo, &hi);
  datamunge_plot_RGB palette[256];
  TRY(datamunge_plot_viridis_colors(256, palette));
  datamunge_plot_FilledContourOptions options = datamunge_plot_FilledContourOptions_default();
  TRY(datamunge_plot_ColorScale_sequential(lo, hi, palette, 256, &options.scale));
  size_t count = 0;
  TRY(datamunge_plot_pretty_ticks(options.scale.low, options.scale.high, 14, &ticks, &count));
  if (count > max - 2) { status = too_large(); goto done; }
  levels = datamunge_alloc((count + 2) * sizeof(double));
  if (!levels) { status = no_memory(); goto done; }
  levels[0] = options.scale.low;
  size_t next = 1;
  for (size_t i = 0; i < count; ++i)
    if (ticks[i] > options.scale.low && ticks[i] < options.scale.high) levels[next++] = ticks[i];
  levels[next++] = options.scale.high;
  options.levels = levels;
  options.n_levels = next;
  options.has_scale = true;
  options.draw_lines = true;
  options.line_color = (datamunge_plot_RGB){255, 255, 255, .5};
  options.color_bar = true;
  options.color_bar_label = TEXT("response");
  TRY(datamunge_plot_add_filled_contours(plot, gx, n, gy, n, rows, n, &options));
  if (x.size) {
    fill = datamunge_alloc(x.size * sizeof(*fill));
    if (!fill) { status = no_memory(); goto done; }
    for (size_t i = 0; i < z.size; ++i) TRY(datamunge_plot_ColorScale_color(&options.scale, AT(z, i), &fill[i]));
    const datamunge_cvec_f64 views[] = {x, y};
    const double* data[2];
    TRY(pack(views, 2, data, &owned));
    TRY(datamunge_plot_points(plot, data[0], x.size, data[1], y.size, TEXT(NULL), (datamunge_plot_RGB){17, 24, 39, 1}, 6.0));
    TRY(datamunge_plot_points_colored(plot, data[0], x.size, data[1], y.size, fill, z.size, 4.5));
  }
  TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, TEXT("Fitted surface")));
done:
  datamunge_free(owned);
  datamunge_free(levels);
  datamunge_free(ticks);
  datamunge_free(fill);
  datamunge_free(rows);
  datamunge_free(workspace);
  return status;
}

#undef VIEW
#undef AT
#undef TEXT
#undef TRY
