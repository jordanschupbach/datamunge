/** @file kernel_regression.h
 *  @brief Nadaraya-Watson regression with fixed or leave-one-out selected bandwidths.
 *
 *  Fits own their training data and are immutable. Predictors are supplied in the column order
 *  of the training design. C++ formula and data-frame integration is in kernel_regression.hpp.
 */
#ifndef DATAMUNGE_STATS_KERNEL_REGRESSION_H
#define DATAMUNGE_STATS_KERNEL_REGRESSION_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Radial weighting kernels. */
typedef enum datamunge_stats_KernelRegressionKernel {
  DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN,     /**< Gaussian; unbounded support. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_EPANECHNIKOV, /**< 0.75 (1 - u²) for u < 1. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM,      /**< One for u <= 1. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_TRIANGULAR    /**< 1 - u for u < 1. */
} datamunge_stats_KernelRegressionKernel;

/** @brief Local-mean geometry and conditional deletion bandwidth search. */
typedef struct datamunge_stats_KernelRegressionOptions {
  datamunge_stats_KernelRegressionKernel kernel; /**< Radial kernel. */
  double bandwidth;                   /**< Positive fixed bandwidth; negative requests selection. */
  size_t n_bandwidth;                 /**< Positive default grid size. */
  bool standardize;                   /**< Center and scale predictors using population moments. */
  datamunge_cvec_f64 bandwidth_candidates; /**< Optional grid in caller order; ignored when bandwidth is fixed. */
} datamunge_stats_KernelRegressionOptions;

/** @brief Defaults to a Gaussian kernel, predictor standardization and a 50-point search.
 *  @return Default fit controls.
 *  @par Example
 *  @code
 *  datamunge_stats_KernelRegressionOptions opts = datamunge_stats_KernelRegressionOptions_default();
 *  opts.bandwidth = 1;
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_KernelRegressionOptions datamunge_stats_KernelRegressionOptions_default(void);

/** @brief Validates controls independent of the training data.
 *  Candidate values are validated when training requests cross-validation.
 *  @param options Fit controls, or NULL for defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @see datamunge_stats_KernelRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegressionOptions_check(
    const datamunge_stats_KernelRegressionOptions* options);

/** @brief Immutable fitted kernel regressor. Release using datamunge_stats_KernelRegression_free(). */
typedef struct datamunge_stats_KernelRegression datamunge_stats_KernelRegression;

/** @brief Fits the kernel regressor to a numeric design and finite responses.
 *  Automatic selection evaluates each candidate with direct leave-one-out predictions using the
 *  frozen full-sample predictor preprocessing. Only complete finite coverage is eligible. The
 *  first minimum wins. A fixed bandwidth may leave some training deletions unsupported.
 *  @param x At least two finite design rows and one predictor.
 *  @param y One finite response per row.
 *  @param options Fit controls, or NULL for defaults.
 *  @param out Receives the owned fit on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or DATAMUNGE_RUNTIME_ERROR when no candidate is eligible.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 2, 4};
 *  datamunge_stats_KernelRegressionOptions opts = datamunge_stats_KernelRegressionOptions_default();
 *  opts.bandwidth = 1;
 *  datamunge_stats_KernelRegression* fit = NULL;
 *  datamunge_stats_KernelRegression_create(datamunge_cmat_f64_of(x, 3, 1),
 *      datamunge_cvec_f64_of(y, 3), &opts, &fit);
 *  if (fit) {
 *    const datamunge_stats_KernelRegressionView fitted = datamunge_stats_KernelRegression_view(fit);
 *    const datamunge_stats_KernelRegressionErrors loo = datamunge_stats_KernelRegression_training_errors(fit, true);
 *    double residual[3];
 *    datamunge_stats_KernelRegressionBandwidthDiagnostic bandwidth;
 *    datamunge_stats_KernelRegressionErrors errors;
 *    datamunge_stats_KernelRegression_training_residuals(fit, datamunge_vec_f64_of(residual, 3));
 *    datamunge_stats_KernelRegression_bandwidth_diagnostics(fit, &bandwidth, 1);
 *    datamunge_stats_KernelRegression_score(fit, fitted.observed, fitted.fitted, &errors);
 *    (void)loo;
 *  }
 *  datamunge_stats_KernelRegression_free(fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_KernelRegressionOptions* options, datamunge_stats_KernelRegression** out);

/** @brief Releases a fit and all borrowed views from it. NULL is accepted.
 *  @param model Owned model.
 *  @see datamunge_stats_KernelRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API void datamunge_stats_KernelRegression_free(datamunge_stats_KernelRegression* model);

/** @brief Read-only training details that remain valid until the model is freed. */
typedef struct datamunge_stats_KernelRegressionView {
  size_t observations;       /**< Number of retained training rows. */
  size_t predictors;         /**< Expanded design width. */
  double bandwidth;          /**< Chosen positive bandwidth in the model's distance units. */
  bool selected;             /**< Whether the bandwidth was selected by cross-validation. */
  datamunge_cvec_f64 feature_mean;  /**< Predictor means, or zeros with standardization disabled. */
  datamunge_cvec_f64 feature_scale; /**< Predictor scales, one for exact constants or with standardization disabled. */
  datamunge_cvec_f64 observed;      /**< Original training responses. */
  datamunge_cvec_f64 fitted;        /**< Conditional leave-one-out training predictions. */
  datamunge_cvec_f64 full_fitted;   /**< Full-sample predictions at training coordinates. */
  datamunge_cvec_f64 leverage;      /**< Diagonal of the full-sample smoother. */
  datamunge_cvec_f64 effective_n;   /**< Full-sample weight effective sample sizes. */
  datamunge_cvec_f64 loo_effective_n; /**< Deletion weight effective sample sizes. */
  datamunge_cvec_f64 bandwidth_grid;  /**< Selection candidates in caller/default order, empty for fixed bandwidth. */
  datamunge_cvec_f64 cv_mse;          /**< Selection objectives; infinity for candidates without complete finite coverage. */
} datamunge_stats_KernelRegressionView;

/** @brief Borrows training arrays and selected bandwidth.
 *  @param model Fitted model, which must outlive the returned views.
 *  @return Read-only fit details.
 *  @see datamunge_stats_KernelRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRegressionView datamunge_stats_KernelRegression_view(
    const datamunge_stats_KernelRegression* model);

/** @brief Writes observed minus leave-one-out prediction in training order.
 *  @param model Fitted model.
 *  @param out Caller buffer with one slot per training observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid output.
 *  @see datamunge_stats_KernelRegression_view()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_training_residuals(
    const datamunge_stats_KernelRegression* model, datamunge_vec_f64 out);

/** @brief Coverage state of a single query row. */
typedef enum datamunge_stats_KernelRegressionQueryState {
  DATAMUNGE_STATS_KERNEL_REGRESSION_OK,                  /**< Finite prediction. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_MISSING_PREDICTOR,   /**< A coordinate was absent. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_NONFINITE_PREDICTOR, /**< A coordinate was nonfinite after scaling. */
  DATAMUNGE_STATS_KERNEL_REGRESSION_NO_SUPPORT          /**< No finite local prediction. */
} datamunge_stats_KernelRegressionQueryState;

/** @brief Scalar diagnostics of one query in native row order. */
typedef struct datamunge_stats_KernelRegressionPrediction {
  double prediction;       /**< Local mean, NaN for an unsupported or invalid query. */
  size_t positive_weights; /**< Positive numerically represented weights. */
  double effective_n;      /**< 1 / sum(w²), NaN without weights. */
  double nearest_distance; /**< Nearest training distance; NaN for invalid predictors. */
  datamunge_stats_KernelRegressionQueryState state; /**< Coverage or predictor state. */
} datamunge_stats_KernelRegressionPrediction;

/** @brief Supplies one raw query coordinate in row-major evaluation order.
 *  Later coordinates in a row are skipped after a missing or nonfinite predictor.
 *  @param context Caller state.
 *  @param row Query row index.
 *  @param column Design column index.
 *  @param value Receives the coordinate when present.
 *  @param present Receives whether the coordinate exists.
 *  @return DATAMUNGE_OK or a status propagated by the predictor.
 *  @see datamunge_stats_KernelRegression_predict_rows()
 */
typedef datamunge_status (*datamunge_stats_KernelRegressionFeatureAt)(
    void* context, size_t row, size_t column, double* value, bool* present);

/** @brief Predicts rows from a strided numeric query design.
 *  @param model Fitted model.
 *  @param x Query coordinates with the training design's width.
 *  @param predictions Optional output records, one per query row.
 *  @param weights Optional query-by-training weight matrix, or a zeroed view to omit.
 *  Invalid and unsupported rows receive NaN weights. Output storage must not alias the query.
 *  After an error, earlier results may already have been written.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  // With fit from datamunge_stats_KernelRegression_create():
 *  const double x[] = {.5, 1.5};
 *  datamunge_stats_KernelRegressionPrediction predictions[2];
 *  double query_weights[6], smoother[9]; // fit has three training rows
 *  datamunge_stats_KernelRegression_predict(fit, datamunge_cmat_f64_of(x, 2, 1),
 *      predictions, datamunge_mat_f64_of(query_weights, 2, 3));
 *  datamunge_stats_KernelRegression_smoothing_matrix(fit, datamunge_mat_f64_of(smoother, 3, 3));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_predict(
    const datamunge_stats_KernelRegression* model, datamunge_cmat_f64 x,
    datamunge_stats_KernelRegressionPrediction* predictions, datamunge_mat_f64 weights);

/** @brief Predicts row-aligned results from a coordinate callback.
 *  @param model Fitted model.
 *  @param rows Query row count.
 *  @param feature_at Coordinate reader.
 *  @param context Caller state passed to the reader.
 *  @param predictions Optional output records, one per query row.
 *  @param weights Optional query-by-training weight matrix, or a zeroed view to omit.
 *  @return The same statuses as datamunge_stats_KernelRegression_predict(), or a callback failure.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_predict_rows(
    const datamunge_stats_KernelRegression* model, size_t rows, datamunge_stats_KernelRegressionFeatureAt feature_at,
    void* context, datamunge_stats_KernelRegressionPrediction* predictions, datamunge_mat_f64 weights);

/** @brief Computes the full-sample training smoother matrix.
 *  @param model Fitted model.
 *  @param out Square caller output with one row and column per training observation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_stats_KernelRegression_predict()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_smoothing_matrix(
    const datamunge_stats_KernelRegression* model, datamunge_mat_f64 out);

/** @brief Conditional errors over finite-prediction rows. */
typedef struct datamunge_stats_KernelRegressionErrors {
  size_t n;             /**< Covered row count. */
  double coverage;      /**< Covered fraction of responses, NaN for empty input. */
  double mse;           /**< Mean squared error, NaN without coverage. */
  double rmse;          /**< Root mean squared error. */
  double mae;           /**< Mean absolute error. */
  double r2;            /**< R² about the covered mean, NaN for constant responses or zero coverage. */
  double baseline_rmse; /**< Error of the training-only response mean on the same rows. */
} datamunge_stats_KernelRegressionErrors;

/** @brief Calculates held-out errors, using the training mean as the baseline.
 *  @param model Fitted model.
 *  @param actual Finite responses.
 *  @param predicted One prediction per response; nonfinite entries are excluded.
 *  @param out Receives errors, including a zero covered count when no prediction is finite.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a shape error or nonfinite response.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_score(
    const datamunge_stats_KernelRegression* model, datamunge_cvec_f64 actual, datamunge_cvec_f64 predicted,
    datamunge_stats_KernelRegressionErrors* out);

/** @brief Calculates errors on the full fitted or conditional deletion predictions.
 *  @param model Fitted model.
 *  @param leave_one_out True to use conditional deletion predictions.
 *  @return Errors for the selected set of predictions.
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRegressionErrors datamunge_stats_KernelRegression_training_errors(
    const datamunge_stats_KernelRegression* model, bool leave_one_out);

/** @brief Errors and degrees of freedom at the fitted bandwidth. */
typedef struct datamunge_stats_KernelRegressionSummary {
  datamunge_stats_KernelRegressionErrors loo;  /**< Conditional leave-one-out errors. */
  datamunge_stats_KernelRegressionErrors full; /**< Full-sample errors. */
  double effective_df;                        /**< Sum of the smoother's diagonal. */
  bool search_boundary;                       /**< Selected bandwidth is at either grid endpoint. */
} datamunge_stats_KernelRegressionSummary;

/** @brief Calculates fit summaries in original response units.
 *  @param model Fitted model.
 *  @return Conditional and apparent errors and effective degrees of freedom.
 *  @see datamunge_stats_KernelRegression_score()
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRegressionSummary datamunge_stats_KernelRegression_summary(
    const datamunge_stats_KernelRegression* model);

/** @brief One row of conditional bandwidth diagnostics. */
typedef struct datamunge_stats_KernelRegressionBandwidthDiagnostic {
  double bandwidth;        /**< Candidate bandwidth. */
  size_t loo_n;             /**< Covered leave-one-out row count. */
  double coverage;          /**< Covered fraction. */
  double conditional_mse;  /**< MSE of covered rows, NaN when none are covered. */
  double objective_mse;    /**< MSE used for selection, or infinity for incomplete coverage. */
  bool eligible;           /**< Objective is finite. */
  bool selected;           /**< First occurrence of the chosen bandwidth. A fixed bandwidth is selected. */
} datamunge_stats_KernelRegressionBandwidthDiagnostic;

/** @brief Writes diagnostics in candidate order, or one row for a fixed bandwidth.
 *  @param model Fitted model.
 *  @param rows Caller output with the length of the candidate grid or one for a fixed bandwidth.
 *  @param count Number of output slots.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid output.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_bandwidth_diagnostics(
    const datamunge_stats_KernelRegression* model, datamunge_stats_KernelRegressionBandwidthDiagnostic* rows, size_t count);

/** @brief Generates a padded native grid for a fit with one predictor.
 *  @param model One-feature fitted model.
 *  @param grid Output with at least two grid points, in original coordinate units.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for shape or range errors.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_fit_grid(
    const datamunge_stats_KernelRegression* model, datamunge_vec_f64 grid);

/** @brief Draws an observed scatter and a fitted curve with gaps at unsupported points.
 *  @param plot Destination.
 *  @param x,y Packed observed coordinates, each of length count.
 *  @param count Number of observations; zero omits the scatter.
 *  @param grid,predicted Packed coordinates and finite or NaN predictions, each of length grid_count.
 *  @param grid_count Number of grid points.
 *  @param x_name,y_name Axis labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or a plot builder error.
 *
 *  @par Example
 *  @code
 *  // With a one-feature fit from datamunge_stats_KernelRegression_create():
 *  double x[12], y[12];
 *  datamunge_stats_KernelRegressionPrediction prediction[12];
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_KernelRegression_fit_grid(fit, datamunge_vec_f64_of(x, 12));
 *    datamunge_stats_KernelRegression_predict(fit, datamunge_cmat_f64_of(x, 12, 1),
 *        prediction, (datamunge_mat_f64){0});
 *    for (size_t i = 0; i < 12; ++i) y[i] = prediction[i].prediction;
 *    datamunge_stats_KernelRegression_plot_fit(&plot, NULL, NULL, 0, x, y, 12,
 *        datamunge_text_of("x"), datamunge_text_of("y"));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_plot_fit(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, const double* grid, const double* predicted, size_t grid_count,
    datamunge_text x_name, datamunge_text y_name);

/** @brief Plots observed values against leave-one-out predictions.
 *  @param model Fitted model.
 *  @param plot Destination.
 *  @return The native predicted-versus-actual plot status.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_plot_predicted_vs_actual(
    const datamunge_stats_KernelRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots conditional leave-one-out residuals.
 *  @param model Fitted model.
 *  @param plot Destination.
 *  @return The native residual plot status.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_plot_residuals_vs_fitted(
    const datamunge_stats_KernelRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots the complete-coverage objectives on a logarithmic bandwidth axis.
 *  Ineligible candidates leave gaps; equal bandwidths remain in caller order.
 *  @param model Fitted model with a selection grid.
 *  @param plot Destination.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a fixed bandwidth, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_LENGTH_ERROR, or a plot builder error.
 *
 *  @par Example
 *  See datamunge_stats_KernelRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRegression_plot_cv_curve(
    const datamunge_stats_KernelRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Provides the historical label used in a printed model summary.
 *  @param kernel Kernel identifier.
 *  @return Borrowed static string, "invalid" for unsupported values.
 *
 *  @par Example
 *  @code
 *  const char* name = datamunge_stats_KernelRegressionKernel_name(DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN);
 *  @endcode
 */
DATAMUNGE_C_API const char* datamunge_stats_KernelRegressionKernel_name(datamunge_stats_KernelRegressionKernel kernel);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KERNEL_REGRESSION_H */
