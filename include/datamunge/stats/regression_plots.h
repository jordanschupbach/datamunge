/** @file regression_plots.h
 *  @brief Model-agnostic regression summaries, interval diagnostics and plot layers.
 *
 *  C++: datamunge/stats/regression_plots.hpp. Plot functions append to a builder,
 *  usually an empty plot. A builder error can leave layers already added.
 */
#ifndef DATAMUNGE_STATS_REGRESSION_PLOTS_H
#define DATAMUNGE_STATS_REGRESSION_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Labels and diagnostics for predicted-actual and residual plots.
 *
 *  @par Example
 *  See datamunge_stats_RegressionPlotOptions_default().
 */
typedef struct datamunge_stats_RegressionPlotOptions {
  datamunge_text title;        /**< Empty uses the plot's default. */
  datamunge_text x_label;      /**< Empty uses the plot's default. */
  datamunge_text y_label;      /**< Empty uses the plot's default. */
  datamunge_text series_label; /**< Scatter legend label, including an explicitly empty label. */
  bool smooth;                /**< Add LOWESS to the residual plot. */
  bool summary;               /**< Include R² and RMSE in the predicted-actual subtitle. */
} datamunge_stats_RegressionPlotOptions;

/** @brief Defaults to the label "predictions", LOWESS and a summary subtitle.
 *  @return Options with default title and axis labels.
 *
 *  @par Example
 *  @code
 *  datamunge_stats_RegressionPlotOptions opts = datamunge_stats_RegressionPlotOptions_default();
 *  opts.summary = false;
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_RegressionPlotOptions datamunge_stats_RegressionPlotOptions_default(void);

/** @brief Summary over the rows where observations and predictions are both finite.
 *
 *  @par Example
 *  See datamunge_stats_regression_summary().
 */
typedef struct datamunge_stats_RegressionSummary {
  size_t n;    /**< Number of paired finite rows. */
  double rmse; /**< Root mean squared residual. */
  double mae;  /**< Mean absolute residual. */
  double r2;   /**< R² about the observed mean, zero for constant observations. */
  double bias; /**< Mean observed minus predicted. */
} datamunge_stats_RegressionSummary;

/** @brief Computes RMSE, MAE, R² and mean residual.
 *  @param observed Observed responses.
 *  @param predicted Predictions, one per observed response.
 *  @param out Receives the summary on success.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for missing output,
 *          unequal lengths or no finite pairs.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 4}, y[] = {1, 2, 3, 6};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_stats_RegressionSummary out;
 *  datamunge_stats_regression_summary(observed, predicted, &out); // out.rmse == 1
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_regression_summary(datamunge_cvec_f64 observed,
    datamunge_cvec_f64 predicted, datamunge_stats_RegressionSummary* out);

/** @brief Plots finite predicted-actual pairs and an identity line on equal axis ranges.
 *  @param plot Destination.
 *  @param observed Actual responses on x.
 *  @param predicted Predicted responses on y, one per observation.
 *  @param options Optional labels and summary setting. NULL uses the defaults.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for unequal lengths or no finite pairs,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 4}, y[] = {1, 2, 3, 6};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_predicted_vs_actual(&plot, observed, predicted, NULL);
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_predicted_vs_actual(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted,
    const datamunge_stats_RegressionPlotOptions* options);

/** @brief Plots observed-minus-predicted residuals against the finite predictions.
 *  Adds a horizontal zero line and optional LOWESS if at least three points remain and x varies.
 *  @param plot Destination.
 *  @param observed Observed responses.
 *  @param predicted Predicted responses, one per observation.
 *  @param options Optional labels and smoother setting. NULL uses the defaults.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for unequal lengths or no finite pairs,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 4}, y[] = {1, 2, 3, 6};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_residuals_vs_fitted(&plot, observed, predicted, NULL);
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_residuals_vs_fitted(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted,
    const datamunge_stats_RegressionPlotOptions* options);

/** @brief Draws a residual density histogram with a kernel density and fitted normal.
 *  @param plot Destination.
 *  @param residuals At least two finite values, ignoring nonfinite residuals.
 *  @param bins Histogram bin count, or zero to use the Freedman–Diaconis rule.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for too few finite residuals,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double residuals[] = {0, -2, 1, 3};
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_residual_distribution(&plot, datamunge_cvec_f64_of(residuals, 4), 0);
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_residual_distribution(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 residuals, size_t bins);

/** @brief Draws one residual diagnostic panel with a zero line and LOWESS for varying x.
 *  @param plot Destination.
 *  @param predictor Predictor values.
 *  @param residuals Residuals, one per predictor. At least three pairs must be finite.
 *  @param name Predictor label, also included in the title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for unequal lengths or too few finite
 *          pairs, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 4}, y[] = {.2, -.1, .3, -.4};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_residuals_vs_predictor(&plot, observed, predicted, datamunge_text_of("size"));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_residuals_vs_predictor(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 predictor, datamunge_cvec_f64 residuals, datamunge_text name);

/** @brief Grid and canvas for a group of residual diagnostics.
 *  Render each panel with datamunge_stats_plot_residuals_vs_predictor().
 *  @param count Number of predictors, at least one.
 *  @param name_count Number of supplied predictor names, equal to count.
 *  @param requested_columns Column count to clamp between one and count.
 *  @param rows Receives the number of rows, in row-major panel order.
 *  @param columns Receives the clamped number of columns.
 *  @param width Receives canvas width in pixels.
 *  @param height Receives canvas height in pixels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched counts or missing outputs,
 *          or DATAMUNGE_LENGTH_ERROR when dimensions do not fit in an int.
 *
 *  @par Example
 *  @code
 *  size_t rows, columns;
 *  int width, height;
 *  datamunge_stats_residuals_by_predictor_shape(5, 5, 2, &rows, &columns, &width, &height);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_residuals_by_predictor_shape(size_t count, size_t name_count,
    size_t requested_columns, size_t* rows, size_t* columns, int* width, int* height);

/** @brief Owned regression error characteristic curve. Release with datamunge_stats_RecCurve_clear().
 *
 *  @par Example
 *  See datamunge_stats_rec_curve().
 */
typedef struct datamunge_stats_RecCurve {
  double* tolerance; /**< Sorted distinct tolerances beginning at zero. */
  double* accuracy;  /**< Share of residuals with error at or below each tolerance. */
  size_t count;      /**< Number of values in each array. */
  double area_over;  /**< Area over the step curve up to its highest tolerance. */
} datamunge_stats_RecCurve;

/** @brief Releases a result and zeros its fields. NULL and a zero-initialized result are accepted.
 *  @param curve Result to clear.
 *
 *  @par Example
 *  @code
 *  datamunge_stats_RecCurve c = {0};
 *  datamunge_stats_RecCurve_clear(&c);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_RecCurve_clear(datamunge_stats_RecCurve* curve);

/** @brief Computes finite-pair error tolerances, accuracies and the area over the step curve.
 *  @param observed Observations.
 *  @param predicted Predictions, one per observation.
 *  @param squared True for squared errors, false for absolute errors.
 *  @param out Receives an owned curve on success. Clear any previous result before reuse.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for unequal lengths or no finite pairs,
 *          DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3}, y[] = {1, 2, 5};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_stats_RecCurve curve = {0};
 *  datamunge_stats_rec_curve(observed, predicted, false, &curve);
 *  datamunge_stats_RecCurve_clear(&curve);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_rec_curve(datamunge_cvec_f64 observed,
    datamunge_cvec_f64 predicted, bool squared, datamunge_stats_RecCurve* out);

/** @brief Plots model REC steps and their areas, with an optional mean-only baseline.
 *  @param plot Destination.
 *  @param observed Observed responses.
 *  @param predictions One vector of predictions per model, each as long as observed.
 *  @param count Number of model vectors.
 *  @param names Optional model labels.
 *  @param name_count Zero for numbering, otherwise one per model.
 *  @param baseline Add a model predicting the mean finite observation.
 *  @return DATAMUNGE_OK, validation, workspace and allocation errors from datamunge_stats_rec_curve(),
 *          DATAMUNGE_INVALID_ARGUMENT for a mismatched label count, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3}, y[] = {1, 2, 5};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_rec(&plot, observed, &predicted, 1, NULL, 0, true);
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_rec(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, const datamunge_cvec_f64* predictions, size_t count,
    const datamunge_text* names, size_t name_count, bool baseline);

/** @brief Supplies borrowed interval bounds for a single nominal level.
 *  Bound arrays must remain readable until the next callback call or until coverage evaluation returns.
 *  @param context Caller state.
 *  @param level Nominal coverage in (0, 1).
 *  @param lower Receives a view of lower bounds.
 *  @param upper Receives a view of upper bounds.
 *  @return DATAMUNGE_OK or a status propagated by datamunge_stats_coverage_curve().
 *
 *  @par Example
 *  See datamunge_stats_coverage_curve().
 */
typedef datamunge_status (*datamunge_stats_IntervalAtLevel)(
    void* context, double level, datamunge_cvec_f64* lower, datamunge_cvec_f64* upper);

/** @brief Owned coverage curve. Release with datamunge_stats_CoverageCurve_clear().
 *
 *  @par Example
 *  See datamunge_stats_coverage_curve().
 */
typedef struct datamunge_stats_CoverageCurve {
  double* nominal;    /**< Nominal levels, in requested order. */
  double* observed;   /**< Empirical fractions lying within the supplied intervals. */
  double* lower;      /**< Lower Wilson 95% limits of the observed fractions. */
  double* upper;      /**< Upper Wilson 95% limits of the observed fractions. */
  double* mean_width; /**< Mean upper-minus-lower distance at each level. */
  size_t count;       /**< Number of values in each array. */
} datamunge_stats_CoverageCurve;

/** @brief Releases a result and zeros its fields. NULL and a zero-initialized result are accepted.
 *  @param curve Result to clear.
 *
 *  @par Example
 *  @code
 *  datamunge_stats_CoverageCurve c = {0};
 *  datamunge_stats_CoverageCurve_clear(&c);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_CoverageCurve_clear(datamunge_stats_CoverageCurve* curve);

/** @brief Evaluates prediction interval coverage, Wilson limits and mean widths.
 *  Calls the interval provider once per level in input order. Observation/bound triples
 *  containing a nonfinite value are skipped. Ties at the bounds are covered.
 *  @param observed Observed responses.
 *  @param intervals Callback supplying one interval per observed response.
 *  @param context Passed to the callback.
 *  @param levels Nominal coverages in (0, 1). Empty uses .5, .6, .7, .8, .9, .95, .99.
 *  @param out Receives an owned result on success. Clear any previous result before reuse.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid levels, missing or incorrectly
 *          sized bounds, or no finite intervals, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or the callback's status.
 *
 *  @par Example
 *  @code
 *  static datamunge_status example_intervals(void* data, double level, datamunge_cvec_f64* lower,
 *      datamunge_cvec_f64* upper) {
 *    double* bounds = data;
 *    bounds[0] = -level;
 *    bounds[1] = level;
 *    *lower = datamunge_cvec_f64_of(bounds, 1);
 *    *upper = datamunge_cvec_f64_of(bounds + 1, 1);
 *    return DATAMUNGE_OK;
 *  }
 *
 *  void coverage_example(void) {
 *    const double observed[] = {.7};
 *    double bounds[2];
 *    datamunge_stats_CoverageCurve curve = {0};
 *    datamunge_stats_coverage_curve(datamunge_cvec_f64_of(observed, 1), example_intervals, bounds,
 *        (datamunge_cvec_f64){0}, &curve);
 *    datamunge_stats_CoverageCurve_clear(&curve);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_coverage_curve(datamunge_cvec_f64 observed,
    datamunge_stats_IntervalAtLevel intervals, void* context, datamunge_cvec_f64 levels,
    datamunge_stats_CoverageCurve* out);

/** @brief Writes pointwise equal-tail normal prediction intervals.
 *  @param mean Predicted means.
 *  @param sd Predicted standard deviations, one per mean.
 *  @param level Nominal coverage, mapped to the normal quantile at 0.5 + level / 2.
 *  @param lower Caller-owned lower bounds, one per mean.
 *  @param upper Caller-owned upper bounds, one per mean. Output arrays must not overlap.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for lengths, missing storage or an invalid probability.
 *
 *  @par Example
 *  @code
 *  const double mean[] = {0}, sd[] = {1};
 *  double lower[1], upper[1];
 *  datamunge_stats_normal_intervals(datamunge_cvec_f64_of(mean, 1), datamunge_cvec_f64_of(sd, 1), .95,
 *      datamunge_vec_f64_of(lower, 1), datamunge_vec_f64_of(upper, 1)); // upper[0] is about 1.96
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_normal_intervals(datamunge_cvec_f64 mean,
    datamunge_cvec_f64 sd, double level, datamunge_vec_f64 lower, datamunge_vec_f64 upper);

/** @brief Borrows the four series needed to plot a prediction-interval coverage curve.
 *
 *  @par Example
 *  See datamunge_stats_plot_coverage().
 */
typedef struct datamunge_stats_CoverageView {
  datamunge_cvec_f64 nominal;  /**< Nominal levels. */
  datamunge_cvec_f64 observed; /**< Empirical coverage. */
  datamunge_cvec_f64 lower;    /**< Lower Wilson bounds. */
  datamunge_cvec_f64 upper;    /**< Upper Wilson bounds. */
} datamunge_stats_CoverageView;

/** @brief Plots coverage against nominal levels with Wilson bars and a diagonal reference.
 *  @param plot Destination.
 *  @param curves Curves to draw in order.
 *  @param count Number of curves.
 *  @param names Optional curve labels.
 *  @param name_count Zero for numbered curves, otherwise one per curve.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for label or vector mismatches,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double nominal[] = {.9}, empirical[] = {.88}, lower[] = {.84}, upper[] = {.92};
 *  const datamunge_stats_CoverageView curve = {
 *      datamunge_cvec_f64_of(nominal, 1), datamunge_cvec_f64_of(empirical, 1), datamunge_cvec_f64_of(lower, 1), datamunge_cvec_f64_of(upper, 1)};
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_coverage(&plot, &curve, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_coverage(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoverageView* curves, size_t count, const datamunge_text* names, size_t name_count);

/** @brief Draws prediction intervals ordered by prediction, highlighting observations outside.
 *  Equal predictions keep their original order. NaN predictions follow ordered predictions.
 *  @param plot Destination.
 *  @param observed Observations.
 *  @param predicted Fitted values.
 *  @param lower Lower bounds.
 *  @param upper Upper bounds. All four vectors need the same positive length.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0, 5}, y[] = {0, 1};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  const double lo[] = {-1, 0}, hi[] = {1, 2};
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_prediction_intervals(&plot, observed, predicted,
 *        datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(hi, 2));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_prediction_intervals(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 observed, datamunge_cvec_f64 predicted, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper);

/** @brief Borrows a one-dimensional fitted curve and its optional confidence and prediction bands.
 *
 *  @par Example
 *  See datamunge_stats_plot_fit_bands().
 */
typedef struct datamunge_stats_FitBands {
  datamunge_cvec_f64 x;                /**< Strictly increasing grid. */
  datamunge_cvec_f64 fit;              /**< Fitted values on the grid. */
  datamunge_cvec_f64 confidence_lower; /**< Confidence lower bounds, empty if omitted. */
  datamunge_cvec_f64 confidence_upper; /**< Confidence upper bounds, empty if omitted. */
  datamunge_cvec_f64 prediction_lower; /**< Prediction lower bounds, empty if omitted. */
  datamunge_cvec_f64 prediction_upper; /**< Prediction upper bounds, empty if omitted. */
} datamunge_stats_FitBands;

/** @brief Plots observations, a fitted curve and optional ribbons.
 *  With a prediction band, the subtitle counts observations within interpolated bounds.
 *  @param plot Destination.
 *  @param x Observed predictor.
 *  @param y Observed response, one per predictor.
 *  @param bands Fit and optional bands on an increasing grid of two or more points.
 *  @param x_name Predictor axis label.
 *  @param y_name Response axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for size or grid errors,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, y[] = {.1, .9};
 *  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(x, sizeof(x) / sizeof(x[0]));
 *  const datamunge_cvec_f64 predicted = datamunge_cvec_f64_of(y, sizeof(y) / sizeof(y[0]));
 *  const double fit[] = {0, 1}, lo[] = {-.5, .5}, hi[] = {.5, 1.5};
 *  const datamunge_stats_FitBands bands = {.x = observed,
 *      .fit = datamunge_cvec_f64_of(fit, 2), .prediction_lower = datamunge_cvec_f64_of(lo, 2), .prediction_upper = datamunge_cvec_f64_of(hi, 2)};
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_plot_fit_bands(&plot, observed, predicted, &bands,
 *        datamunge_text_of("x"), datamunge_text_of("response"));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_fit_bands(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, const datamunge_stats_FitBands* bands,
    datamunge_text x_name, datamunge_text y_name);

/** @brief Evaluates a fitted surface at one pair of predictors.
 *  @param context Caller state.
 *  @param x First coordinate.
 *  @param y Second coordinate.
 *  @param out Receives the fitted response.
 *  @return DATAMUNGE_OK or a status propagated by datamunge_stats_plot_fitted_surface().
 *
 *  @par Example
 *  See datamunge_stats_plot_fitted_surface().
 */
typedef datamunge_status (*datamunge_stats_SurfaceFit)(void* context, double x, double y, double* out);

/** @brief Plots fitted contours and observations on a shared response color scale.
 *  @param plot Destination.
 *  @param fit Callback, evaluated with x outermost and y innermost.
 *  @param context Passed to the callback.
 *  @param box {xmin, xmax, ymin, ymax}, both axes strictly increasing.
 *  @param x First coordinate of observations.
 *  @param y Second coordinate of observations.
 *  @param z Observed response. x, y and z have equal lengths and may all be empty.
 *  @param resolution Grid points per axis, at least four after clamping.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions or box,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a callback or plot builder error.
 *
 *  @par Example
 *  @code
 *  static datamunge_status example_fit(void* data, double x, double y, double* out) {
 *    (void)data;
 *    *out = x * y;
 *    return DATAMUNGE_OK;
 *  }
 *
 *  void surface_example(void) {
 *    const double box[] = {0, 1, 0, 1};
 *    const datamunge_cvec_f64 empty = {0};
 *    datamunge_plot_RPlot* canvas = NULL;
 *    if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *      datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *      datamunge_stats_plot_fitted_surface(&plot, example_fit, NULL, box, empty, empty, empty, 12);
 *      datamunge_plot_RPlot_free(canvas);
 *    }
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_fitted_surface(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_SurfaceFit fit, void* context, const double box[4], datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_cvec_f64 z, size_t resolution);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_REGRESSION_PLOTS_H */
