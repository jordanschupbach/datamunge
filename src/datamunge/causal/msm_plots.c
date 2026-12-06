/** @file msm_plots.c
 *  @brief Plot-builder panels for longitudinal weights and fitted MSM dose-response.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/msm_plots.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/random/distributions.h>

#include <fenv.h>
#include <math.h>
#include <stdlib.h>

/** @brief Reference line color. */
static const datamunge_plot_RGB ink = {17, 24, 39, 1};
/** @brief Whisker color. */
static const datamunge_plot_RGB grey = {107, 114, 128, 1};
/** @brief Color of the median and fitted curve. */
static const datamunge_plot_RGB blue = {37, 99, 235, 1};
/** @brief Color of the means. */
static const datamunge_plot_RGB red = {220, 38, 38, 1};

/** @brief Weight observation before grouping by time. */
typedef struct TimedWeight {
  double time;   /**< Time or interval. */
  double weight; /**< Positive case weight. */
  size_t row;    /**< Original row, for retaining the first observed representation of a time. */
} TimedWeight;

/** @brief Coordinates and summaries of the interval panel. */
typedef struct WeightPanel {
  double* time;    /**< Sorted distinct times. */
  double* mean;    /**< Log10 means. */
  double* q1;      /**< Log10 lower quartiles. */
  double* q3;      /**< Log10 upper quartiles. */
  double* lo;      /**< Log10 first percentiles. */
  double* hi;      /**< Log10 99th percentiles. */
  double* median;  /**< Log10 medians. */
  double* left;    /**< Left edge of each box. */
  double* right;   /**< Right edge of each box. */
  size_t size;     /**< Number of time groups. */
  double mean_lo;  /**< Smallest mean on the natural scale. */
  double mean_hi;  /**< Largest mean on the natural scale. */
  double maximum;  /**< Largest individual weight. */
} WeightPanel;

/** @brief Reports allocation or formatting failure.
 *  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status plot_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_msm: allocation failed");
}

/** @brief Orders a time cluster by time, then weight, then row.
 *  @param lhs First weight record.
 *  @param rhs Second weight record.
 *  @return Negative, zero, or positive according to the ordering. */
static int compare_observations(const void* lhs, const void* rhs) {
  const TimedWeight* a = lhs;
  const TimedWeight* b = rhs;
  if (a->time != b->time) return a->time < b->time ? -1 : 1;
  if (a->weight != b->weight) return a->weight < b->weight ? -1 : 1;
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Compares numeric doses.
 *  @param lhs First dose.
 *  @param rhs Second dose.
 *  @return Negative, zero, or positive according to the ordering. */
static int compare_doses(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs, b = *(const double*)rhs;
  return (a > b) - (a < b);
}

/** @brief Interpolates a type-7 quantile from one time interval's sorted weights.
 *  @param rows Sorted rows belonging to the interval.
 *  @param n Number of rows in that interval.
 *  @param p Requested quantile probability.
 *  @return Interpolated natural-scale weight. */
static double weight_quantile(const TimedWeight* rows, size_t n, double p) {
  const double h = ((double)n - 1) * p;
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : lo;
  return rows[lo].weight + (h - (double)lo) * (rows[hi].weight - rows[lo].weight);
}

/** @brief Summarizes sorted time groups in the original weight summation order.
 *  @param rows Rows sorted by time and weight.
 *  @param n Number of rows.
 *  @param panel Receives interval coordinates and statistics. */
static void weight_summaries(const TimedWeight* rows, size_t n, WeightPanel* panel) {
  for (size_t start = 0, end; start < n; start = end) {
    end = start + 1;
    while (end < n && rows[end].time == rows[start].time) ++end;
    const size_t count = end - start;
    size_t first = start;
    double mean = 0;
    for (size_t i = start; i < end; ++i) {
      mean += rows[i].weight / (double)count;
      if (rows[i].row < rows[first].row) first = i;
    }
    const size_t k = panel->size++;
    panel->time[k] = rows[first].time;
    panel->mean[k] = log10(mean);
    panel->q1[k] = log10(weight_quantile(rows + start, count, .25));
    panel->q3[k] = log10(weight_quantile(rows + start, count, .75));
    panel->lo[k] = log10(weight_quantile(rows + start, count, .01));
    panel->hi[k] = log10(weight_quantile(rows + start, count, .99));
    panel->median[k] = log10(weight_quantile(rows + start, count, .5));
    if (rows[end - 1].weight > panel->maximum) panel->maximum = rows[end - 1].weight;
    if (mean < panel->mean_lo) panel->mean_lo = mean;
    if (mean > panel->mean_hi) panel->mean_hi = mean;
  }
}

/** @brief Formats a three-number subtitle with the nearest-rounding rules of the C++ formatter.
 *  @param text Destination buffer.
 *  @param size Destination buffer capacity.
 *  @param pattern Numeric format with three values and a trailing string.
 *  @param a First numeric value.
 *  @param b Second numeric value.
 *  @param c Third numeric value.
 *  @param suffix Trailing text, which may be empty.
 *  @return Number of bytes or a negative formatting error. */
static int subtitle(char* text, size_t size, const char* pattern, double a, double b, double c, const char* suffix) {
  const int rounding = fegetround();
  const int changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int len = datamunge_text_snprintf(text, size, pattern, a, b, c, suffix);
  if (changed) fesetround(rounding);
  return len;
}

/** @brief Applies a panel's title, subtitle and axis labels.
 *  @param plot Destination builder.
 *  @param title Title string.
 *  @param sub Subtitle string.
 *  @param x Horizontal axis label.
 *  @param y Vertical axis label string.
 *  @return DATAMUNGE_OK or a plot builder status. */
static datamunge_status panel_labels(datamunge_plot_PlotBuilder* plot, const char* title, const char* sub,
                                     datamunge_text x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Draws the weighted distribution panel in its original layer order.
 *  @param plot Destination builder.
 *  @param w Prepared interval summaries and geometry scratch space.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a plot builder status. */
static datamunge_status draw_weight_panel(datamunge_plot_PlotBuilder* plot, WeightPanel w) {
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, ink, 1));
  const size_t n = w.size;
  const double step = n > 1 ? (w.time[n - 1] - w.time[0]) / (double)(n - 1) : 1.0;
  const double half = .22 * step;
  double ylo = -.1, yhi = .1;
  for (size_t k = 0; k < n; ++k) {
    w.left[k] = w.time[k] - half;
    w.right[k] = w.time[k] + half;
    const double x[] = {w.left[k], w.right[k], w.right[k], w.left[k]};
    const double y[] = {w.q1[k], w.q1[k], w.q3[k], w.q3[k]};
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, y, 4, (datamunge_plot_RGB){191, 219, 254, 1}, true));
    if (w.lo[k] < ylo) ylo = w.lo[k];
    if (w.hi[k] > yhi) yhi = w.hi[k];
  }
  DATAMUNGE_TRY(datamunge_plot_segments(plot, w.time, n, w.lo, n, w.time, n, w.q1, n, grey, 1.4));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, w.time, n, w.q3, n, w.time, n, w.hi, n, grey, 1.4));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, w.left, n, w.median, n, w.right, n, w.median, n, blue, 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(plot, w.time, n, w.mean, n, datamunge_text_of("mean"), red, 5));
  char sub[160];
  const int len = subtitle(sub, sizeof sub, "means %.3g to %.3g; largest weight %.3g%s",
                           w.mean_lo, w.mean_hi, w.maximum, "");
  if (len < 0 || (size_t)len >= sizeof sub) return plot_memory();
  DATAMUNGE_TRY(panel_labels(plot, "Weights by interval", sub, datamunge_text_of("Time"),
                              "log10 weight (box: quartiles; whiskers: 1%-99%)"));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, w.time[0] - 2 * half, w.time[n - 1] + 2 * half));
  return datamunge_plot_PlotSettings_set_y_limits(settings, ylo - .08 * (yhi - ylo), yhi + .25 * (yhi - ylo));
}

/** @brief Builds the weight groups and draws their panel.
 *  @param plot Destination builder.
 *  @param weights Validated positive row weights.
 *  @param times Time of each row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a plot builder status. */
static datamunge_status weight_panel(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 weights, datamunge_cvec_f64 times) {
  const size_t n = weights.size;
  TimedWeight* rows = datamunge_calloc(n, sizeof *rows);
  double* work = datamunge_calloc(n, 9 * sizeof *work);
  if (!rows || !work) {
    datamunge_free(rows);
    datamunge_free(work);
    return plot_memory();
  }
  WeightPanel w = {
      .time = work, .mean = work + n, .q1 = work + 2*n, .q3 = work + 3*n, .lo = work + 4*n,
      .hi = work + 5*n, .median = work + 6*n, .left = work + 7*n, .right = work + 8*n,
      .mean_lo = 1e300, .mean_hi = -1e300};
  for (size_t i = 0; i < n; ++i)
    rows[i] = (TimedWeight){datamunge_cvec_f64_get(times, i), datamunge_cvec_f64_get(weights, i), i};
  qsort(rows, n, sizeof *rows, compare_observations);
  weight_summaries(rows, n, &w);
  const datamunge_status status = draw_weight_panel(plot, w);
  datamunge_free(work);
  datamunge_free(rows);
  return status;
}

/** @brief Transforms a dose prediction through the MSM link.
 *  @param eta Linear predictor.
 *  @param family Model family.
 *  @return Outcome mean or probability. */
static double dose_mean(double eta, datamunge_causal_MsmFamily family) {
  return family == DATAMUNGE_CAUSAL_MSM_LOGISTIC ? 1 / (1 + exp(-eta)) : eta;
}

/** @brief Builds the ordered dose-response curve and its pointwise interval.
 *  @param plot Destination builder.
 *  @param coefficients Two coefficients.
 *  @param covariance Row-major 2 by 2 covariance.
 *  @param family Outcome family.
 *  @param grid Non-NaN doses.
 *  @param label Dose label.
 *  @param confidence Confidence level.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a plot or distribution status. */
static datamunge_status dose_panel(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 coefficients,
    datamunge_cvec_f64 covariance, datamunge_causal_MsmFamily family, datamunge_cvec_f64 grid,
    datamunge_text label, double confidence) {
  double z;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(.5 + confidence / 2, 0, 1, &z));
  const size_t n = grid.size;
  double* dose = datamunge_calloc(n, 4 * sizeof(double));
  if (!dose) return plot_memory();
  double* estimate = dose + n;
  double* lo = dose + 2*n;
  double* hi = dose + 3*n;
  for (size_t i = 0; i < n; ++i) dose[i] = datamunge_cvec_f64_get(grid, i);
  qsort(dose, n, sizeof(double), compare_doses);
  const double intercept = datamunge_cvec_f64_get(coefficients, 0), slope = datamunge_cvec_f64_get(coefficients, 1);
  const double c0 = datamunge_cvec_f64_get(covariance, 0), c1 = datamunge_cvec_f64_get(covariance, 1);
  const double c3 = datamunge_cvec_f64_get(covariance, 3);
  for (size_t i = 0; i < n; ++i) {
    const double x = dose[i], eta = intercept + slope * x, variance = c0 + 2 * x * c1 + x * x * c3;
    const double se = sqrt(variance > 0 ? variance : 0);
    estimate[i] = dose_mean(eta, family);
    lo[i] = dose_mean(eta - z * se, family);
    hi[i] = dose_mean(eta + z * se, family);
  }
  datamunge_status status = datamunge_plot_ribbon(plot, dose, n, lo, n, hi, n, (datamunge_plot_RGB){37,99,235,.18});
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_line(plot, dose, n, estimate, n, datamunge_text_of(""), blue, 2.4);
  datamunge_free(dose);
  if (status != DATAMUNGE_OK) return status;
  char sub[160];
  const double margin = z * sqrt(c3);
  const int logistic = family == DATAMUNGE_CAUSAL_MSM_LOGISTIC;
  const int len = subtitle(sub, sizeof sub, "slope %.3g (%.3g, %.3g)%s", slope, slope - margin, slope + margin,
                           logistic ? " on the log-odds scale" : "");
  if (len < 0 || (size_t)len >= sizeof sub) return plot_memory();
  return panel_labels(plot, "Fitted dose-response", sub, label,
      logistic ? "P(outcome) under the regime" : "Mean outcome under the regime");
}

datamunge_status datamunge_causal_plot_msm(datamunge_plot_PlotBuilder* weights_panel,
    datamunge_plot_PlotBuilder* dose_plot, datamunge_cvec_f64 weights, datamunge_cvec_f64 time,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 covariance, datamunge_causal_MsmFamily family,
    datamunge_cvec_f64 dose_grid, datamunge_text dose_label, double confidence) {
  if (!weights.size || weights.size != time.size || !weights.data || !time.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: one time per weight");
  if (coefficients.size != 2 || covariance.size != 4 || !coefficients.data || !covariance.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: need a fit with an intercept, one dose coefficient and its covariance");
  if (dose_grid.size < 2 || !dose_grid.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: need at least two dose values");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: confidence must lie in (0, 1)");
  if (!weights_panel || !dose_plot || (dose_label.size && !dose_label.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: missing panel builder or label");
  for (size_t i = 0; i < weights.size; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i);
    if (!(w > 0) || !isfinite(w))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: weights must be positive and finite");
  }
  for (size_t i = 0; i < time.size; ++i)
    if (isnan(datamunge_cvec_f64_get(time, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: times must not be NaN");
  for (size_t i = 0; i < dose_grid.size; ++i)
    if (isnan(datamunge_cvec_f64_get(dose_grid, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_msm: dose values must not be NaN");
  DATAMUNGE_TRY(weight_panel(weights_panel, weights, time));
  return dose_panel(dose_plot, coefficients, covariance, family, dose_grid, dose_label, confidence);
}
