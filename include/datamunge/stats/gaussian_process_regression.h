/** @file gaussian_process_regression.h
 *  @brief Exact RBF Gaussian-process regression on an expanded numeric design.
 *
 *  A successful fit owns its training data and factorization. Prediction methods accept
 *  expanded designs in the same column order. C++ formula and missing-row handling are in
 *  datamunge/stats/gaussian_process_regression.hpp.
 */
#ifndef DATAMUNGE_STATS_GAUSSIAN_PROCESS_REGRESSION_H
#define DATAMUNGE_STATS_GAUSSIAN_PROCESS_REGRESSION_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Settings for the profiled likelihood and RBF distances. */
typedef struct datamunge_stats_GaussianProcessRegressionOptions {
  double length_scale;       /**< Positive fixed scale, or negative for grid selection. */
  double noise_ratio;         /**< Nonnegative fixed noise ratio, or negative for grid selection. */
  size_t n_length_scale_grid; /**< Positive grid count over [0.1 sqrt(p), 3 sqrt(p)]. */
  size_t n_noise_grid;         /**< Positive grid count over [1e-4, 1]. */
  bool standardize;           /**< Center and scale predictors using population moments. */
  double jitter_ratio;        /**< Nonnegative numerical ridge relative to signal variance. */
} datamunge_stats_GaussianProcessRegressionOptions;

/** @brief Defaults to 20 length scales, 15 noise ratios, standardization and 1e-8 jitter.
 *  @return Default options.
 *  @par Example
 *  @code
 *  datamunge_stats_GaussianProcessRegressionOptions options = datamunge_stats_GaussianProcessRegressionOptions_default();
 *  options.noise_ratio = .05;
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_GaussianProcessRegressionOptions
datamunge_stats_GaussianProcessRegressionOptions_default(void);

/** @brief Checks settings before resolving a design.
 *  @param options Settings to check, or NULL to use the defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid settings.
 *  @see datamunge_stats_GaussianProcessRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegressionOptions_check(
    const datamunge_stats_GaussianProcessRegressionOptions* options);

/** @brief Immutable fitted model. Release with datamunge_stats_GaussianProcessRegression_free(). */
typedef struct datamunge_stats_GaussianProcessRegression datamunge_stats_GaussianProcessRegression;

/** @brief Fits a GP and profiles the signal variance on a bounded hyperparameter grid.
 *  The response is always standardized. A deviation below 1e-12 uses unit scale.
 *  Signal variance is floored at 1e-12 and jitter is excluded from observation noise.
 *  @param x Nonempty design of finite coordinates, one row per observation and at least one column.
 *  @param y Finite responses, one per row.
 *  @param options Kernel and preprocessing settings, or NULL for the defaults.
 *  @param out Receives the fitted model on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for bad options, shapes or values,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR for a
 *          failed factorization or invalid fitted variance.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, y[] = {-1, 1};
 *  datamunge_stats_GaussianProcessRegressionOptions opts = datamunge_stats_GaussianProcessRegressionOptions_default();
 *  opts.length_scale = 1;
 *  opts.noise_ratio = .1;
 *  datamunge_stats_GaussianProcessRegression* gp = NULL;
 *  datamunge_stats_GaussianProcessRegression_create(datamunge_cmat_f64_of(x, 2, 1),
 *      datamunge_cvec_f64_of(y, 2), &opts, &gp);
 *  if (gp) {
 *    const datamunge_stats_GaussianProcessRegressionView fit = datamunge_stats_GaussianProcessRegression_view(gp);
 *    const datamunge_stats_GaussianProcessFitSummary summary = datamunge_stats_GaussianProcessRegression_summary(gp);
 *    (void)fit;
 *    (void)summary;
 *  }
 *  datamunge_stats_GaussianProcessRegression_free(gp);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_create(datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, const datamunge_stats_GaussianProcessRegressionOptions* options,
    datamunge_stats_GaussianProcessRegression** out);

/** @brief Releases a fitted model. NULL is accepted.
 *  @param model Owned model.
 *  @see datamunge_stats_GaussianProcessRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API void datamunge_stats_GaussianProcessRegression_free(datamunge_stats_GaussianProcessRegression* model);

/** @brief One candidate in length-scale-major and noise-ratio-minor order. */
typedef struct datamunge_stats_GaussianProcessCandidate {
  double length_scale;            /**< Candidate RBF length scale. */
  double noise_ratio;              /**< Candidate physical noise-to-signal ratio. */
  double signal_variance;          /**< Profiled signal variance, or NaN on failure. */
  double log_likelihood;           /**< Standardized-response log likelihood, or negative infinity. */
  double log_likelihood_original;  /**< Log likelihood in the original response units. */
  bool selected;                   /**< Candidate has the selected pair of parameters. */
} datamunge_stats_GaussianProcessCandidate;

/** @brief Borrowed fit details that remain valid until the model is freed. */
typedef struct datamunge_stats_GaussianProcessRegressionView {
  datamunge_stats_GaussianProcessRegressionOptions options; /**< Validated settings. */
  size_t observations;             /**< Number of training rows. */
  size_t predictors;               /**< Expanded design width. */
  double length_scale;             /**< Selected positive length scale. */
  double noise_ratio;              /**< Selected nonnegative noise ratio. */
  double signal_variance;          /**< Profiled signal variance in standardized response units. */
  double log_likelihood;           /**< Selected log likelihood in standardized response units. */
  double response_mean;            /**< Retained response mean. */
  double response_scale;           /**< Retained response scale, with the tiny-scale fallback. */
  datamunge_cvec_f64 feature_scale; /**< Per-feature scales. */
  datamunge_cvec_f64 length_grid;   /**< Candidate length scales. */
  datamunge_cvec_f64 length_profile; /**< Best log likelihood for each length scale. */
  datamunge_cvec_f64 observed;      /**< Original responses in training order. */
  datamunge_cvec_f64 fitted;        /**< Conditional leave-one-out means in response units. */
  datamunge_cvec_f64 posterior;     /**< Full-data posterior training means in response units. */
  datamunge_cvec_f64 loo_sd;        /**< Conditional held-out observation SDs, excluding jitter. */
  const datamunge_stats_GaussianProcessCandidate* search; /**< Candidates in evaluation order. */
  size_t search_count;             /**< Number of candidate records. */
} datamunge_stats_GaussianProcessRegressionView;

/** @brief Borrows fitted values, preprocessing scales, and search results.
 *  @param model Fitted model, which must outlive the returned view.
 *  @return Borrowed fit details.
 *  @see datamunge_stats_GaussianProcessRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_GaussianProcessRegressionView
datamunge_stats_GaussianProcessRegression_view(const datamunge_stats_GaussianProcessRegression* model);

/** @brief Fit diagnostics evaluated in the original response units. */
typedef struct datamunge_stats_GaussianProcessFitSummary {
  double log_likelihood_original; /**< Selected original-response log density. */
  double noise_variance;          /**< Noise variance in standardized response units, excluding jitter. */
  double signal_variance_y;       /**< Signal variance in squared response units. */
  double noise_variance_y;        /**< Noise variance in squared response units. */
  double rmse;                    /**< Conditional leave-one-out RMSE. */
  double r_squared;               /**< Conditional leave-one-out R²; one for constant response. */
  double posterior_rmse;          /**< Training RMSE of the full-data posterior means. */
} datamunge_stats_GaussianProcessFitSummary;

/** @brief Computes regression diagnostics with preprocessing and hyperparameters held fixed.
 *  @param model Fitted model.
 *  @return Likelihood, variances, and residual diagnostics.
 *  @see datamunge_stats_GaussianProcessRegression_view()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_GaussianProcessFitSummary
datamunge_stats_GaussianProcessRegression_summary(const datamunge_stats_GaussianProcessRegression* model);

/** @brief Evaluates the selected log density in original response units.
 *  @param model Fitted model.
 *  @return Standardized log likelihood minus n times the log response scale.
 *  @see datamunge_stats_GaussianProcessRegression_summary()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API double datamunge_stats_GaussianProcessRegression_log_marginal_likelihood_original(
    const datamunge_stats_GaussianProcessRegression* model);

/** @brief Computes the standard-normal quantile for a central interval.
 *  @param level Finite probability in (0, 1).
 *  @param out Receives the nonnegative quantile.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid level.
 *  @see datamunge_stats_GaussianProcessRegression_predict()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_interval_quantile(double level, double* out);

/** @brief Caller-owned output buffers for pointwise predictions. */
typedef struct datamunge_stats_GaussianProcessRegressionPrediction {
  datamunge_vec_f64 fit;    /**< Posterior means. */
  datamunge_vec_f64 se_fit; /**< Posterior SDs in original response units. */
  datamunge_vec_f64 lower;  /**< Lower central pointwise bounds. */
  datamunge_vec_f64 upper;  /**< Upper central pointwise bounds. */
} datamunge_stats_GaussianProcessRegressionPrediction;

/** @brief Predicts latent or noisy observations at expanded query rows.
 *  @param model Fitted model.
 *  @param query Expanded design with one row per query.
 *  @param level Finite central interval probability in (0, 1).
 *  @param observation_noise Add physical observation noise to each predicted variance.
 *  @param out Four nonoverlapping output vectors, each as long as the query. They must not alias query storage.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or DATAMUNGE_RUNTIME_ERROR for invalid posterior numerics.
 *  @see datamunge_stats_GaussianProcessRegression_create()
 *
 *  @par Example
 *  @code
 *  // After fitting gp as in datamunge_stats_GaussianProcessRegression_create():
 *  const double query[] = {.25, .75}, observed[] = {0, 0};
 *  double fit[2], sd[2], lower[2], upper[2], covariance[4], noisy_sd[2], noisy_lower[2], noisy_upper[2];
 *  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(query, 2, 1);
 *  const datamunge_stats_GaussianProcessRegressionPrediction out = {
 *      datamunge_vec_f64_of(fit, 2), datamunge_vec_f64_of(sd, 2),
 *      datamunge_vec_f64_of(lower, 2), datamunge_vec_f64_of(upper, 2)};
 *  datamunge_stats_GaussianProcessRegression_predict(gp, design, .95, false, out);
 *  datamunge_stats_GaussianProcessRegression_covariance(gp, design, false, false,
 *      datamunge_mat_f64_of(covariance, 2, 2));
 *  datamunge_stats_GaussianProcessRegression_observation_intervals(gp, .95, datamunge_cvec_f64_of(fit, 2),
 *      datamunge_cvec_f64_of(sd, 2), datamunge_vec_f64_of(noisy_sd, 2),
 *      datamunge_vec_f64_of(noisy_lower, 2), datamunge_vec_f64_of(noisy_upper, 2));
 *  datamunge_stats_GaussianProcessScore score;
 *  datamunge_stats_GaussianProcessRegression_score(datamunge_cvec_f64_of(observed, 2), (datamunge_cvec_u8){0},
 *      datamunge_cvec_f64_of(fit, 2), datamunge_cvec_f64_of(noisy_sd, 2),
 *      datamunge_cvec_f64_of(lower, 2), datamunge_cvec_f64_of(upper, 2),
 *      datamunge_cvec_f64_of(noisy_lower, 2), datamunge_cvec_f64_of(noisy_upper, 2), &score);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_predict(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_cmat_f64 query, double level,
    bool observation_noise, datamunge_stats_GaussianProcessRegressionPrediction out);

/** @brief Writes prior or conditioned covariance in original response units.
 *  @param model Fitted model.
 *  @param query Expanded design with one row per query.
 *  @param prior True for the fitted prior, false to condition on training data.
 *  @param observation_noise Add physical noise to the posterior diagonal, ignored for the prior.
 *  @param out Square caller output, with one row and column per query.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or DATAMUNGE_RUNTIME_ERROR for invalid posterior numerics.
 *  @see datamunge_stats_GaussianProcessRegression_predict()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_covariance(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_cmat_f64 query, bool prior,
    bool observation_noise, datamunge_mat_f64 out);

/** @brief Adds physical observation noise to existing pointwise latent standard deviations.
 *  @param model Fitted model.
 *  @param level Central Gaussian probability in (0, 1).
 *  @param fit Latent posterior means.
 *  @param latent_sd Latent posterior standard deviations.
 *  @param sd Receives observation SDs.
 *  @param lower Receives observation lower bounds.
 *  @param upper Receives observation upper bounds. All vectors have the same size.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @see datamunge_stats_GaussianProcessRegression_predict()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_observation_intervals(
    const datamunge_stats_GaussianProcessRegression* model, double level, datamunge_cvec_f64 fit,
    datamunge_cvec_f64 latent_sd, datamunge_vec_f64 sd, datamunge_vec_f64 lower, datamunge_vec_f64 upper);

/** @brief Calibration metrics over rows with a present response and finite prediction. */
typedef struct datamunge_stats_GaussianProcessScore {
  size_t n;                      /**< Scoreable rows. */
  double rmse;                   /**< Root mean squared residual. */
  double mae;                    /**< Mean absolute residual. */
  double r_squared;              /**< R² about the mean of scoreable responses. */
  double latent_coverage;        /**< Fraction of responses inside latent intervals. */
  double observation_coverage;   /**< Fraction of responses inside observation intervals. */
  double mean_observation_width; /**< Average width of observation intervals. */
  double mean_nlpd;              /**< Mean negative log predictive density, NaN for zero predictive SD. */
} datamunge_stats_GaussianProcessScore;

/** @brief Scores rows of a posterior prediction table.
 *  @param actual Observed responses.
 *  @param present Optional mask of present responses, empty when all are present.
 *  @param fit Posterior means. Nonfinite values mark unscored rows.
 *  @param sd Observation standard deviations.
 *  @param latent_lower Lower latent bounds.
 *  @param latent_upper Upper latent bounds.
 *  @param obs_lower Lower observation bounds.
 *  @param obs_upper Upper observation bounds.
 *  @param out Receives scores on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for bad shapes, nonfinite present
 *          responses, or no scoreable rows.
 *  @see datamunge_stats_GaussianProcessRegression_observation_intervals()
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_score(datamunge_cvec_f64 actual,
    datamunge_cvec_u8 present, datamunge_cvec_f64 fit, datamunge_cvec_f64 sd, datamunge_cvec_f64 latent_lower,
    datamunge_cvec_f64 latent_upper, datamunge_cvec_f64 obs_lower, datamunge_cvec_f64 obs_upper,
    datamunge_stats_GaussianProcessScore* out);

/** @brief Writes conditional leave-one-out residuals and standardized residuals.
 *  @param model Fitted model.
 *  @param residual Receives original-scale residuals in training order.
 *  @param z Receives residuals divided by held-out observation SD, NaN for zero SD.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for wrong output shapes.
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_residuals(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_vec_f64 residual, datamunge_vec_f64 z);

/** @brief Generates a padded one-feature grid in the original coordinate units.
 *  @param model Fitted model with one feature.
 *  @param grid Caller vector with at least two grid points.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible dimensions.
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_fit_grid(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_vec_f64 grid);

/** @brief Draws data, posterior means and the pointwise latent bounds.
 *  @param plot Destination builder.
 *  @param x Non-null contiguous observed predictor values, or NULL if count is zero.
 *  @param y Contiguous observed responses, one per predictor.
 *  @param count Number of paired observations.
 *  @param grid Contiguous grid coordinates.
 *  @param predicted Predicted means, one per grid coordinate.
 *  @param lower Lower latent bounds, one per grid coordinate.
 *  @param upper Upper latent bounds, one per grid coordinate.
 *  @param grid_count Number of grid points.
 *  @param x_name Predictor axis label.
 *  @param y_name Response axis label.
 *  @return DATAMUNGE_OK or a plot layer error.
 *
 *  @par Example
 *  @code
 *  // After fitting gp on one predictor as in datamunge_stats_GaussianProcessRegression_create():
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    double grid[30], mean[30], sd[30], lower[30], upper[30];
 *    datamunge_stats_GaussianProcessRegression_fit_grid(gp, datamunge_vec_f64_of(grid, 30));
 *    const datamunge_stats_GaussianProcessRegressionPrediction out = {
 *        datamunge_vec_f64_of(mean, 30), datamunge_vec_f64_of(sd, 30),
 *        datamunge_vec_f64_of(lower, 30), datamunge_vec_f64_of(upper, 30)};
 *    datamunge_stats_GaussianProcessRegression_predict(gp, datamunge_cmat_f64_of(grid, 30, 1), .95, false, out);
 *    datamunge_stats_GaussianProcessRegression_plot_fit(&plot, NULL, NULL, 0, grid, mean,
 *        lower, upper, 30, datamunge_text_of("x"), datamunge_text_of("y"));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_plot_fit(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, const double* grid, const double* predicted,
    const double* lower, const double* upper, size_t grid_count, datamunge_text x_name, datamunge_text y_name);

/** @brief Adds the length-scale profile and marks the selected candidate.
 *  @param model Fitted model.
 *  @param plot Destination builder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a fixed length scale, or a plot layer error.
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_plot_length_scale_profile(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots the observed responses against conditional deletion means.
 *  @param model Fitted model.
 *  @param plot Destination builder.
 *  @return Status of the native predicted-actual diagnostic.
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_plot_predicted_vs_actual(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots conditional deletion residuals against the fitted means.
 *  @param model Fitted model.
 *  @param plot Destination builder.
 *  @return Status of the native residual diagnostic.
 *
 *  @par Example
 *  See datamunge_stats_GaussianProcessRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GaussianProcessRegression_plot_residuals_vs_fitted(
    const datamunge_stats_GaussianProcessRegression* model, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GAUSSIAN_PROCESS_REGRESSION_H */
