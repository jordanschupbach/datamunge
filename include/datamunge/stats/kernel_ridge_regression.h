/** @file kernel_ridge_regression.h
 *  @brief Centered kernel ridge fitting and fixed-metric and fold-refitted validation.
 *
 *  Native functions take resolved numeric designs. The C++ formula and DataFrame
 *  interface is in datamunge/stats/kernel_ridge_regression.hpp.
 */
#ifndef DATAMUNGE_STATS_KERNEL_RIDGE_REGRESSION_H
#define DATAMUNGE_STATS_KERNEL_RIDGE_REGRESSION_H

#include <datamunge/plot/plot.h>
#include <datamunge/random/random.h>

DATAMUNGE_C_BEGIN

/** @brief Exact kernel ridge fitting and internal selection controls. */
typedef struct datamunge_stats_KernelRidgeRegressionOptions {
  datamunge_text kernel;              /**< Case-sensitive rbf, linear, or polynomial. */
  double lambda;                     /**< Nonnegative sum-loss penalty; negative selects from a grid. */
  double gamma;                      /**< Positive nonlinear scale; negative selects from a grid. Ignored for linear. */
  double degree;                     /**< Positive integer polynomial degree. */
  double coef0;                      /**< Nonnegative polynomial offset. */
  size_t n_lambda_grid;              /**< Positive default penalty grid size. */
  size_t n_gamma_grid;               /**< Positive default nonlinear scale grid size. */
  bool standardize;                  /**< Center and scale each predictor using fitting rows. */
  bool fit_intercept;                /**< Free unpenalized intercept via double centering. */
  datamunge_cvec_f64 lambda_candidates; /**< Optional penalty grid in caller order. */
  datamunge_cvec_f64 gamma_candidates;  /**< Optional nonlinear scale grid in caller order. */
} datamunge_stats_KernelRidgeRegressionOptions;

/** @brief Defaults to RBF, both searches, population scaling, and an unpenalized intercept.
 *  @return Default controls with borrowed static kernel name.
 *  @see datamunge_stats_KernelRidgeRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRidgeRegressionOptions datamunge_stats_KernelRidgeRegressionOptions_default(void);

/** @brief Checks active controls and explicit active candidate values.
 *  @param options Options, or NULL for defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegressionOptions_check(
    const datamunge_stats_KernelRidgeRegressionOptions* options);

/** @brief Immutable owned fit. Clear with datamunge_stats_KernelRidgeRegression_free(). */
typedef struct datamunge_stats_KernelRidgeRegression datamunge_stats_KernelRidgeRegression;

/** @brief Fits a dense centered/raw Gram system and exact fixed-metric deletion predictions.
 *  With positive penalty, deletion uses the spectral inverse diagonal. At zero, the pseudoinverse
 *  is recomputed on each deleted Gram submatrix. Internal selection uses the first strict
 *  complete minimum, with gamma outermost and lambda innermost.
 *  @param x Finite design with at least two rows and one predictor.
 *  @param y Finite responses in training order.
 *  @param options Controls, or NULL for defaults. A fit does not borrow them.
 *  @param out Receives the owned fit on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or DATAMUNGE_RUNTIME_ERROR for non-PSD or unrepresentable kernel or fit arithmetic.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 2, 4};
 *  datamunge_stats_KernelRidgeRegressionOptions opts = datamunge_stats_KernelRidgeRegressionOptions_default();
 *  opts.kernel = datamunge_text_of("linear");
 *  opts.lambda = .5;
 *  datamunge_stats_KernelRidgeRegression* fit = NULL;
 *  datamunge_stats_KernelRidgeRegression_create(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3), &opts, &fit);
 *  if (fit) {
 *    const datamunge_stats_KernelRidgeRegressionView result = datamunge_stats_KernelRidgeRegression_view(fit);
 *    const datamunge_stats_KernelRidgeDiagnostics d = datamunge_stats_KernelRidgeRegression_diagnostics(fit);
 *    double training[3], loo[3], shrinkage[3];
 *    datamunge_stats_KernelRidgeRegression_residuals(fit, datamunge_vec_f64_of(training, 3), datamunge_vec_f64_of(loo, 3));
 *    datamunge_stats_KernelRidgeRegression_shrinkage(fit, datamunge_vec_f64_of(shrinkage, 3));
 *    (void)result;
 *    (void)d;
 *  }
 *  datamunge_stats_KernelRidgeRegression_free(fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_create(datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, const datamunge_stats_KernelRidgeRegressionOptions* options,
    datamunge_stats_KernelRidgeRegression** out);

/** @brief Releases a fit, including all borrowed views into it. NULL is accepted.
 *  @param model Owned fit.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API void datamunge_stats_KernelRidgeRegression_free(datamunge_stats_KernelRidgeRegression* model);

/** @brief One tested internal hyperparameter pair. */
typedef struct datamunge_stats_KernelRidgeCandidate {
  double gamma;    /**< Kernel scale, one for linear. */
  double lambda;   /**< Sum-loss penalty. */
  double loo_mse;  /**< Fixed-metric deletion loss. */
  double df;       /**< Effective degrees of freedom including any free intercept. */
} datamunge_stats_KernelRidgeCandidate;

/** @brief Borrowed training and search results. Views remain readable until the fit is freed. */
typedef struct datamunge_stats_KernelRidgeRegressionView {
  size_t observations;            /**< Number of fitting observations. */
  size_t predictors;              /**< Number of expanded predictors. */
  size_t rank;                    /**< Positive spectral rank after thresholding. */
  double lambda;                  /**< Selected or fixed penalty. */
  double gamma;                   /**< Selected or fixed scale, one for linear. */
  bool lambda_selected;           /**< Penalty was selected internally. */
  bool gamma_selected;            /**< Nonlinear scale was selected internally. */
  double intercept;               /**< Equivalent raw-kernel intercept. */
  double response_mean;           /**< Fitting-only baseline mean. */
  double df;                      /**< Training smoother trace. */
  datamunge_cvec_f64 feature_mean; /**< Fitting predictor offsets. */
  datamunge_cvec_f64 feature_scale;/**< Fitting positive predictor divisors. */
  datamunge_cmat_f64 design;       /**< Frozen standardized training design. */
  datamunge_cmat_f64 gram;         /**< Selected raw Gram matrix. */
  datamunge_cmat_f64 centered_gram;/**< Optionally centered selected Gram. */
  datamunge_cvec_f64 response;     /**< Original training responses. */
  datamunge_cvec_f64 alpha;        /**< Selected dual coefficients. */
  datamunge_cvec_f64 fitted;       /**< Conditional leave-one-out predictions. */
  datamunge_cvec_f64 training;     /**< Full-fit predictions. */
  datamunge_cvec_f64 leverage;     /**< Selected smoother diagonal. */
  datamunge_cvec_f64 eigenvalue;   /**< Thresholded spectrum of the selected Gram. */
  datamunge_cvec_f64 projection;   /**< Projections of the target on selected modes. */
  datamunge_cvec_f64 lambda_grid;  /**< Penalty search order, empty if fixed. */
  datamunge_cvec_f64 cv_mse;       /**< Losses at selected gamma, aligned to lambda_grid. */
  const datamunge_stats_KernelRidgeCandidate* candidates; /**< Tests in gamma-major order. */
  size_t candidate_count;         /**< Number of internal candidates including a fixed pair. */
  size_t best_candidate;          /**< Index of the first strict minimum. */
} datamunge_stats_KernelRidgeRegressionView;

/** @brief Borrows the selected fit and training records.
 *  @param model Fitted model.
 *  @return Read-only view.
 *  @see datamunge_stats_KernelRidgeRegression_create()
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRidgeRegressionView datamunge_stats_KernelRidgeRegression_view(
    const datamunge_stats_KernelRidgeRegression* model);

/** @brief Predicts expanded numeric queries, optionally returning linear-in-response weights.
 *  Nonfinite predictors or coordinates that cannot be scaled fill their entire output row with NaNs.
 *  @param model Fitted model.
 *  @param x Raw numeric query rows in training column order.
 *  @param out Optional caller vector with one slot per query, or a zeroed view.
 *  @param weights Optional query-by-training output matrix, or a zeroed view. Outputs must not alias inputs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY
 *          or DATAMUNGE_RUNTIME_ERROR on kernel/prediction overflow. A failing call may write a row prefix.
 *
 *  @par Example
 *  @code
 *  // With fit from datamunge_stats_KernelRidgeRegression_create():
 *  const double x[] = {.5, 1.5};
 *  double mean[2], weights[6];
 *  datamunge_stats_KernelRidgeRegression_predict(fit, datamunge_cmat_f64_of(x, 2, 1),
 *      datamunge_vec_f64_of(mean, 2), datamunge_mat_f64_of(weights, 2, 3));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_predict(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_cmat_f64 x, datamunge_vec_f64 out,
    datamunge_mat_f64 weights);

/** @brief Writes the full-fit linear smoother in training row order.
 *  @param model Fitted model.
 *  @param out Writable square matrix with one row and column per training observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a shape mismatch.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_smoothing_matrix(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_mat_f64 out);

/** @brief Fit diagnostics in original response units. */
typedef struct datamunge_stats_KernelRidgeDiagnostics {
  double training_rmse;     /**< Full-fit RMSE. */
  double loo_rmse;          /**< Conditional deletion RMSE. */
  double loo_r_squared;     /**< Deletion R², zero on constant responses. */
  double rkhs_norm_squared; /**< Squared RKHS norm. */
  double objective;         /**< Training sum of squared errors plus penalty times the norm. */
  double system_residual;   /**< Maximum absolute dual system residual. */
  double alpha_sum;         /**< Sum of fitted dual coefficients. */
} datamunge_stats_KernelRidgeDiagnostics;

/** @brief Calculates loss, norm and dual system diagnostics.
 *  @param model Fitted model.
 *  @return Diagnostics for the selected fit.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_stats_KernelRidgeDiagnostics datamunge_stats_KernelRidgeRegression_diagnostics(
    const datamunge_stats_KernelRidgeRegression* model);

/** @brief Calculates fixed-metric deletion RMSE and R².
 *  @param model Fitted model.
 *  @param rmse Receives deletion RMSE if non-NULL.
 *  @param r_squared Receives deletion R² if non-NULL.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API void datamunge_stats_KernelRidgeRegression_loo_metrics(
    const datamunge_stats_KernelRidgeRegression* model, double* rmse, double* r_squared);

/** @brief Writes full-fit and leave-one-out residuals.
 *  @param model Fitted model.
 *  @param training,loo Distinct caller buffers with one slot per training observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for wrong output shapes.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_residuals(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_vec_f64 training, datamunge_vec_f64 loo);

/** @brief Writes shrinkage factors in spectral mode order.
 *  @param model Fitted model.
 *  @param out One slot per training observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a shape mismatch.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_shrinkage(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_vec_f64 out);

/** @brief Held-out metrics against the fitting-only mean baseline. */
typedef struct datamunge_stats_KernelRidgeScore {
  double rmse;          /**< Validation RMSE. */
  double r_squared;     /**< Validation R² about the validation mean. */
  double baseline_rmse; /**< RMSE of the fixed fitting mean. */
} datamunge_stats_KernelRidgeScore;

/** @brief Scores paired finite validation rows.
 *  @param model Fitted model.
 *  @param actual,predicted Nonempty finite response and prediction vectors of equal length.
 *  @param out Receives scores.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for shape or finiteness errors.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_score(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_cvec_f64 actual,
    datamunge_cvec_f64 predicted, datamunge_stats_KernelRidgeScore* out);

/** @brief Computes the padded plotting grid for a one-predictor native fit.
 *  @param model One-feature model.
 *  @param grid Writable vector of at least two raw predictor coordinates.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible dimensions.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_fit_grid(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_vec_f64 grid);

/** @brief Draws a predictor scatter and fitted curve, using packed plot arrays.
 *  @param plot Destination builder.
 *  @param x,y Observed coordinates with count entries.
 *  @param count Number of observed pairs.
 *  @param grid,fit Grid coordinates and means with grid_count entries.
 *  @param grid_count Curve point count.
 *  @param x_name,y_name Axis labels.
 *  @return Plot builder status.
 *
 *  @par Example
 *  @code
 *  // With fit from datamunge_stats_KernelRidgeRegression_create():
 *  const double x[] = {0, 1, 2}, y[] = {0, 2, 4};
 *  double grid[20], means[20];
 *  datamunge_plot_RPlot* canvas = NULL;
 *  if (datamunge_plot_RPlot_create(&canvas) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(canvas);
 *    datamunge_stats_KernelRidgeRegression_fit_grid(fit, datamunge_vec_f64_of(grid, 20));
 *    datamunge_stats_KernelRidgeRegression_predict(fit, datamunge_cmat_f64_of(grid, 20, 1),
 *        datamunge_vec_f64_of(means, 20), (datamunge_mat_f64){0});
 *    datamunge_stats_KernelRidgeRegression_plot_fit(&plot, x, y, 3, grid, means, 20,
 *        datamunge_text_of("x"), datamunge_text_of("y"));
 *    datamunge_plot_RPlot_free(canvas);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_plot_fit(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, const double* grid, const double* fit, size_t grid_count,
    datamunge_text x_name, datamunge_text y_name);

/** @brief Plots observed versus deletion predictions.
 *  @param model Fitted model.
 *  @param plot Destination builder.
 *  @return Status from the native predicted-versus-actual diagnostic.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_plot_predicted_vs_actual(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots deletion residuals against deletion means.
 *  @param model Fitted model.
 *  @param plot Destination builder.
 *  @return Status from the native residual diagnostic.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_plot_residuals_vs_fitted(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief Plots selected-gamma conditional LOO loss against log-penalty.
 *  @param model Fitted model with a penalty search.
 *  @param plot Destination builder.
 *  @return DATAMUNGE_INVALID_ARGUMENT for fixed lambda, DATAMUNGE_NO_MEMORY, or a plot status.
 *
 *  @par Example
 *  See datamunge_stats_KernelRidgeRegression_plot_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KernelRidgeRegression_plot_cv_curve(
    const datamunge_stats_KernelRidgeRegression* model, datamunge_plot_PlotBuilder* plot);

/** @brief A held-out prediction labelled in candidate, fold and original-row order. */
typedef struct datamunge_stats_KernelRidgeCVPrediction {
  size_t candidate;  /**< Candidate index. */
  size_t fold;       /**< Fold index. */
  size_t row;        /**< Original row label. */
  double observed;   /**< Actual response. */
  double prediction; /**< Fold-refitted prediction. */
} datamunge_stats_KernelRidgeCVPrediction;

/** @brief A validation fold and its native loss. */
typedef struct datamunge_stats_KernelRidgeCVFold {
  size_t candidate;   /**< Candidate index. */
  size_t fold;        /**< Fold index. */
  size_t training;    /**< Fitting row count. */
  size_t validation;  /**< Validation row count. */
  double mse;         /**< Fold MSE. */
} datamunge_stats_KernelRidgeCVFold;

/** @brief Owned fold-refitted outputs. Release with datamunge_stats_KernelRidgeCVResult_clear(). */
typedef struct datamunge_stats_KernelRidgeCVResult {
  size_t best_candidate;                 /**< Index of the first minimum pooled loss. */
  size_t candidate_count;                /**< Number of candidate losses. */
  size_t fold_count;                     /**< Number of candidate-fold records. */
  size_t prediction_count;               /**< Number of candidate-row records. */
  size_t predictors;                     /**< Number of feature means/scales per folded fit. */
  double* mse;                           /**< Pooled validation MSE per candidate. */
  datamunge_stats_KernelRidgeCVFold* folds; /**< Fold loss records. */
  datamunge_stats_KernelRidgeCVPrediction* predictions; /**< Held-out rows. */
  double* feature_mean;                  /**< One packed row of predictor offsets per fold record. */
  double* feature_scale;                 /**< One packed row of scales per fold record. */
} datamunge_stats_KernelRidgeCVResult;

/** @brief Releases the result and zeros its fields. NULL and zeroed results are accepted.
 *  @param result Owned validation output.
 *
 *  @par Example
 *  See datamunge_stats_kernel_ridge_cross_validate().
 */
DATAMUNGE_C_API void datamunge_stats_KernelRidgeCVResult_clear(datamunge_stats_KernelRidgeCVResult* result);

/** @brief Supplies a fold-specific fit for a formula adapter.
 *  @param context Caller state.
 *  @param candidate Candidate index.
 *  @param training,validation Compact row IDs into the supplied complete design.
 *  @param predictions One writable slot per validation row.
 *  @param means,scales Writable fitted offsets and scales with one slot per predictor.
 *  @param training_count Receives the number of rows retained by the fold fit.
 *  @param matching_schema Receives false to indicate a resolved schema mismatch.
 *  @return DATAMUNGE_OK or a caller status propagated by the validator.
 */
typedef datamunge_status (*datamunge_stats_KernelRidgeFitFold)(void* context, size_t candidate,
    datamunge_cvec_sz training, datamunge_cvec_sz validation, datamunge_vec_f64 predictions,
    datamunge_vec_f64 means, datamunge_vec_f64 scales, size_t* training_count, bool* matching_schema);

/** @brief Refits fixed candidates inside each held-out fold and selects by pooled validation loss.
 *  @param x Complete design in retained row order.
 *  @param y Corresponding responses.
 *  @param folds Contiguous zero-based fold IDs, one per row.
 *  @param original_rows Optional labels for retained rows, or an empty view to number from zero.
 *  @param candidates Fixed-penalty and fixed-nonlinear-scale controls.
 *  @param count Candidate count.
 *  @param fit_fold Optional custom fold fit for adapters; NULL fits the supplied numeric design.
 *  @param context Passed to fit_fold.
 *  @param out Receives ownership on success; clear before reuse.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a native/callback fitting failure.
 *
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 3, 4}, y[] = {0, 2, 6, 8};
 *  const size_t fold[] = {0, 0, 1, 1};
 *  datamunge_stats_KernelRidgeRegressionOptions candidate = datamunge_stats_KernelRidgeRegressionOptions_default();
 *  candidate.kernel = datamunge_text_of("linear");
 *  candidate.lambda = .5;
 *  datamunge_stats_KernelRidgeCVResult result = {0};
 *  datamunge_stats_kernel_ridge_cross_validate(datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_f64_of(y, 4),
 *      datamunge_cvec_sz_of(fold, 4), (datamunge_cvec_sz){0}, &candidate, 1, NULL, NULL, &result);
 *  datamunge_stats_KernelRidgeCVResult_clear(&result);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_ridge_cross_validate(datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, datamunge_cvec_sz folds, datamunge_cvec_sz original_rows,
    const datamunge_stats_KernelRidgeRegressionOptions* candidates, size_t count,
    datamunge_stats_KernelRidgeFitFold fit_fold, void* context, datamunge_stats_KernelRidgeCVResult* out);

/** @brief Supplies one pair of predictor and already scaled noise draws.
 *  @param context Caller state.
 *  @param x Receives the predictor.
 *  @param noise Receives additive noise in response units.
 *  @return DATAMUNGE_OK or a status propagated to the caller.
 */
typedef datamunge_status (*datamunge_stats_KernelRidgeWaveDraw)(void* context, double* x, double* noise);

/** @brief Generates a noisy sine fixture.
 *  @param source Native random source, required if draw is NULL.
 *  @param noise_sd Finite positive noise SD.
 *  @param x,y,truth Distinct writable vectors of the same length, at least two.
 *  @param draw Optional external paired draw callback.
 *  @param context Passed to draw.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or a draw failure.
 *
 *  @par Example
 *  @code
 *  datamunge_random_SplitMix64 engine;
 *  datamunge_random_SplitMix64_seed(&engine, 42);
 *  datamunge_random_Source random = datamunge_random_SplitMix64_source(&engine);
 *  double x[8], y[8], truth[8];
 *  datamunge_stats_kernel_ridge_wave(&random, .15, datamunge_vec_f64_of(x, 8),
 *      datamunge_vec_f64_of(y, 8), datamunge_vec_f64_of(truth, 8), NULL, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_ridge_wave(datamunge_random_Source* source, double noise_sd,
    datamunge_vec_f64 x, datamunge_vec_f64 y, datamunge_vec_f64 truth,
    datamunge_stats_KernelRidgeWaveDraw draw, void* context);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KERNEL_RIDGE_REGRESSION_H */
