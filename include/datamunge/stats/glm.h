/** @file glm.h
 *  @brief Generalized linear model fitting over prepared designs and formula frames.
 *  C++: datamunge/stats/glm.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GLM_H
#define DATAMUNGE_STATS_GLM_H

#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/formula.h>
#include <datamunge/stats/glm_family.h>

DATAMUNGE_C_BEGIN

/** @brief Observes one accepted IRLS update. The coefficient view is valid during the call.
 *  @param coefficients Current coefficient vector.
 *  @param deviance Weighted deviance at the update.
 *  @param change Relative change in deviance.
 *  @param step Fraction of the proposed step accepted by the line search.
 *  @param userdata Caller-owned context.
 *  @return DATAMUNGE_OK to continue, or a failure status to abort. */
typedef datamunge_status (*datamunge_stats_GLMIteration)(datamunge_cvec_f64 coefficients, double deviance,
    double change, double step, void* userdata);

/** @brief Controls fitting of a numeric design (intercept, if present, is already in the design).
 *  @par Example
 *  @code
 *  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
 *  options.family = DATAMUNGE_STATS_GLM_BINOMIAL;
 *  @endcode
 *  @see datamunge_stats_glm_fit */
typedef struct datamunge_stats_GLMOptions {
  datamunge_stats_GLMFamily family;       /**< Response family. */
  datamunge_stats_GLMBinomialLink link;   /**< Binomial link. */
  size_t max_iter;                        /**< Maximum accepted IRLS updates. */
  double tolerance;                       /**< Positive relative deviance tolerance. */
  int has_intercept;                      /**< Nonzero when the supplied design includes an intercept. */
  datamunge_stats_GLMIteration iteration; /**< Optional synchronous update callback. */
  void* userdata;                         /**< Borrowed callback context. */
} datamunge_stats_GLMOptions;

/** @brief Results of fitting the prepared design. The result owns all arrays.
 *  Matrix arrays are square row-major. Rowwise arrays have the same order as the design.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMResult fit = {0};
 *  datamunge_stats_GLMResult_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_glm_fit */
typedef struct datamunge_stats_GLMResult {
  size_t observations;           /**< Rows fitted. */
  size_t coefficients_count;     /**< Columns fitted. */
  size_t iterations;             /**< Accepted updates. */
  int converged;                  /**< Whether the tolerance was met. */
  int boundary;                   /**< Whether any binomial mean is close to zero or one. */
  double deviance;                /**< Weighted fitted deviance. */
  double null_deviance;           /**< Deviance of the intercept-only or offset-free null. */
  double dispersion;              /**< Fixed unit or estimated Pearson dispersion. */
  double aic;                     /**< Akaike information criterion. */
  double* coefficients;           /**< Final coefficient vector. */
  double* fitted;                 /**< Fitted means. */
  double* linear_predictor;        /**< Fitted link-scale values. */
  double* final_weights;           /**< Weights recomputed at the final coefficients. */
  double* information_inverse;     /**< Unscaled inverse information. */
  double* covariance;              /**< Inverse information scaled by dispersion. */
  double* standard_errors;         /**< Coefficient standard errors. */
  double* test_statistics;         /**< Coefficient divided by its standard error. */
  double* p_values;                /**< Two-sided normal or t p-values. */
  double* leverage;                /**< Diagonal of the weighted hat matrix. */
  double* deviance_residuals;       /**< Signed square roots of weighted deviance. */
  double* pearson_residuals;        /**< Unscaled Pearson residuals. */
  double* standardized_residuals;  /**< Deviance residuals adjusted for leverage and dispersion. */
} datamunge_stats_GLMResult;

/** @brief Owns a fitted GLM and the design and rows retained from a formula frame.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMFormulaFit model = {0};
 *  datamunge_stats_GLMFormulaFit_clear(&model);
 *  @endcode
 *  @see datamunge_stats_glm_fit_formula */
typedef struct datamunge_stats_GLMFormulaFit {
  datamunge_stats_DesignInfo design; /**< Resolved intercept, coefficient labels and factor levels. */
  datamunge_stats_GLMResult fit;     /**< Fit, including dimensions, diagnostic arrays and convergence. */
  double* design_matrix;              /**< Retained row-major design in fit order. */
  double* response;                   /**< Retained outcomes, divided by trials for grouped binomial fits. */
  double* prior_weights;              /**< Effective weight times trials, or NULL without either column. */
  size_t* fitted_rows;                /**< Retained zero-based row indices in the original frame. */
} datamunge_stats_GLMFormulaFit;

/** @brief Borrowed values for the text summary of a fitted GLM.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMSummaryView view = {0};
 *  view.formula = datamunge_text_of("y ~ x");
 *  @endcode
 *  @see datamunge_stats_glm_summary */
typedef struct datamunge_stats_GLMSummaryView {
  datamunge_text formula;                 /**< Original formula text. */
  datamunge_stats_GLMFamily family;        /**< Fitted family. */
  datamunge_stats_GLMBinomialLink link;    /**< Fitted link for a binomial model. */
  int has_intercept;                       /**< Nonzero for an intercept fit. */
  const datamunge_text* names;             /**< One label per fitted coefficient. */
  datamunge_cvec_f64 coefficients;         /**< Coefficient estimates. */
  datamunge_cvec_f64 standard_errors;      /**< Standard errors. */
  datamunge_cvec_f64 statistics;           /**< Wald z or t values. */
  datamunge_cvec_f64 p_values;             /**< Wald probabilities. */
  datamunge_cvec_f64 deviance_residuals;   /**< One residual per observation. */
  double deviance;                         /**< Final deviance. */
  double null_deviance;                    /**< Null-model deviance. */
  double dispersion;                       /**< Fixed or estimated dispersion. */
  double aic;                              /**< Akaike information criterion. */
  size_t iterations;                       /**< Accepted updates. */
  int converged;                           /**< Nonzero if fitting converged. */
  int boundary;                            /**< Nonzero for binomial near-boundary means. */
} datamunge_stats_GLMSummaryView;

/** @brief Returns the conventional GLM family label.
 *  @param family Response family.
 *  @return Static display label, or "unknown".
 *  @par Example
 *  @code
 *  const char* name = datamunge_stats_glm_family_name(DATAMUNGE_STATS_GLM_BINOMIAL);
 *  @endcode
 *  @see datamunge_stats_glm_link_name */
DATAMUNGE_C_API const char* datamunge_stats_glm_family_name(datamunge_stats_GLMFamily family);

/** @brief Returns the conventional GLM link label.
 *  @param family Response family.
 *  @param link Optional alternate link for the binomial family.
 *  @return Static display label, or "unknown".
 *  @par Example
 *  @code
 *  const char* name = datamunge_stats_glm_link_name(DATAMUNGE_STATS_GLM_BINOMIAL, DATAMUNGE_STATS_GLM_PROBIT);
 *  @endcode
 *  @see datamunge_stats_glm_family_name */
DATAMUNGE_C_API const char* datamunge_stats_glm_link_name(datamunge_stats_GLMFamily family,
    datamunge_stats_GLMBinomialLink link);

/** @brief Formats the call, residual quantiles, coefficient table and fit statistics.
 *  Uses locale-independent decimal formatting.
 *  @param view Borrowed fit summary.
 *  @param out Receives the owned NUL-terminated text, released with datamunge_free().
 *  @param size Receives the byte count without the terminator, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  #include <datamunge/base/alloc.h>
 *  int main(void) {
 *    const double residuals[] = {-1, 0, 1}, beta[] = {2}, se[] = {.5}, statistic[] = {4}, p[] = {.05};
 *    const datamunge_text names[] = {datamunge_text_of("(Intercept)")};
 *    const datamunge_stats_GLMSummaryView view = {
 *      .formula = datamunge_text_of("y ~ 1"), .family = DATAMUNGE_STATS_GLM_GAUSSIAN,
 *      .has_intercept = 1, .names = names, .coefficients = datamunge_cvec_f64_of(beta, 1),
 *      .standard_errors = datamunge_cvec_f64_of(se, 1), .statistics = datamunge_cvec_f64_of(statistic, 1),
 *      .p_values = datamunge_cvec_f64_of(p, 1), .deviance_residuals = datamunge_cvec_f64_of(residuals, 3)};
 *    char* text = NULL;
 *    const datamunge_status status = datamunge_stats_glm_summary(&view, &text, NULL);
 *    datamunge_free(text);
 *    return status != DATAMUNGE_OK;
 *  }
 *  @endcode
 *  @see datamunge_stats_glm_fit_formula */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_summary(const datamunge_stats_GLMSummaryView* view,
    char** out, size_t* size);

/** @brief One of the four standard GLM diagnostic panels.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMDiagnostic kind = DATAMUNGE_STATS_GLM_NORMAL_QQ;
 *  @endcode
 *  @see datamunge_stats_glm_diagnostic */
typedef enum datamunge_stats_GLMDiagnostic {
  DATAMUNGE_STATS_GLM_RESIDUALS_VS_FITTED,   /**< Deviance residuals against fitted means. */
  DATAMUNGE_STATS_GLM_NORMAL_QQ,             /**< Sorted standardized residuals against normal quantiles. */
  DATAMUNGE_STATS_GLM_SCALE_LOCATION,        /**< Square roots of absolute standardized residuals against fitted means. */
  DATAMUNGE_STATS_GLM_RESIDUALS_VS_LEVERAGE  /**< Standardized residuals against leverage. */
} datamunge_stats_GLMDiagnostic;

/** @brief Adds a diagnostic scatter and its standard labels to a plot builder.
 *  @param plot Destination plot builder.
 *  @param diagnostic Panel to draw.
 *  @param x Fitted means or leverage as appropriate. Ignored for the normal Q-Q panel.
 *  @param residuals Deviance residuals for residuals versus fitted, standardized residuals otherwise.
 *  @return DATAMUNGE_OK, a plot or quantile status, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double fitted[] = {1, 2, 3}, residuals[] = {-.1, .2, -.1};
 *  datamunge_plot_RPlot* plot = NULL;
 *  datamunge_plot_RPlot_create(&plot);
 *  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *  datamunge_stats_glm_diagnostic(&builder, DATAMUNGE_STATS_GLM_RESIDUALS_VS_FITTED,
 *      datamunge_cvec_f64_of(fitted, 3), datamunge_cvec_f64_of(residuals, 3));
 *  datamunge_plot_RPlot_free(plot);
 *  @endcode
 *  @see datamunge_stats_glm_summary */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_diagnostic(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_GLMDiagnostic diagnostic, datamunge_cvec_f64 x, datamunge_cvec_f64 residuals);

/** @brief Releases an owned formula fit and zeroes it.
 *  @param model Owned or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMFormulaFit model = {0};
 *  datamunge_stats_GLMFormulaFit_clear(&model);
 *  @endcode
 *  @see datamunge_stats_glm_fit_formula */
DATAMUNGE_C_API void datamunge_stats_GLMFormulaFit_clear(datamunge_stats_GLMFormulaFit* model);

/** @brief Resolves a numeric-response formula and fits its complete rows.
 *  Drops grouped binomial rows with zero trials before learning factor levels. A zero-trial
 *  row may have zero or missing successes. The retained row indices refer to the original frame.
 *  @param formula Parsed formula.
 *  @param frame Borrowed complete frame with first_row equal to zero.
 *  @param options IRLS settings, or NULL for defaults. The formula decides the intercept.
 *  @param trials Optional binomial trials-column name, or NULL to fit individual observations.
 *  @param weights Optional positive finite row-weights column name, or NULL for unit weights.
 *  @param out Receives the owned fit, cleared on error. Release with datamunge_stats_GLMFormulaFit_clear().
 *  @return Formula, column access, or IRLS status. Invalid grouped counts and weights return
 *  DATAMUNGE_INVALID_ARGUMENT. Callback errors are propagated unchanged.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 3, 4};
 *  const datamunge_text names[] = {datamunge_text_of("y")};
 *  const datamunge_dstruct_ColumnView columns[] = {{0, 4, y, NULL, NULL}};
 *  const datamunge_stats_FormulaFrame frame = {4, 1, names, columns, 0};
 *  datamunge_stats_Formula formula = {0};
 *  datamunge_stats_GLMFormulaFit model = {0};
 *  datamunge_stats_formula_parse(datamunge_text_of("y ~ 1"), &formula);
 *  datamunge_stats_glm_fit_formula(&formula, &frame, NULL, NULL, NULL, &model);
 *  datamunge_stats_GLMFormulaFit_clear(&model);
 *  datamunge_stats_Formula_free(&formula);
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_fit_formula(const datamunge_stats_Formula* formula,
    const datamunge_stats_FormulaFrame* frame, const datamunge_stats_GLMOptions* options,
    const datamunge_text* trials, const datamunge_text* weights, datamunge_stats_GLMFormulaFit* out);

/** @brief Supplies Gaussian defaults for a design that includes an intercept.
 *  @return Identity-link settings with 25 updates, tolerance 1e-8 and no callback.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_stats_GLMOptions datamunge_stats_GLMOptions_default(void);

/** @brief Releases owned arrays and zeroes the result.
 *  @param result Zero-initialized or owned result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMResult fit = {0};
 *  datamunge_stats_GLMResult_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API void datamunge_stats_GLMResult_clear(datamunge_stats_GLMResult* result);

/** @brief Fits a generalized linear model by iteratively reweighted least squares.
 *
 *  The design must contain every retained row and coefficient column, including any intercept.
 *  Zero-trial rows and missing values must be filtered by the caller before assembling the design.
 *  A finite last iterate is returned at the iteration limit.
 *  @param design Finite numeric design with at least one column.
 *  @param response Finite observed values, or integer successes when trials are supplied.
 *  @param weights Positive finite prior weights, or an empty view for unit weights.
 *  @param trials Positive integer trial counts for grouped binomial, or an empty view.
 *  @param options Family and iteration controls, or NULL for defaults.
 *  @param out Receives the owned result on success. Clear any previous result before calling.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR for oversized designs,
 *  DATAMUNGE_NO_MEMORY, DATAMUNGE_RUNTIME_ERROR for invalid steps, or a solver or callback error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 1, 1, 1};
 *  const double y[] = {1, 2, 3, 4};
 *  datamunge_stats_GLMResult fit = {0};
 *  datamunge_stats_glm_fit(datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_f64_of(y, 4),
 *       (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, NULL, &fit);
 *  datamunge_stats_GLMResult_clear(&fit);
 *  @endcode
 *  @par References
 *  - J. A. Nelder and R. W. M. Wedderburn (1972). Generalized Linear Models. JRSS A 135(3), 370–384.
 *    doi:10.2307/2344614
 *  @see datamunge_stats_GLMOptions_default */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_fit(datamunge_cmat_f64 design, datamunge_cvec_f64 response,
    datamunge_cvec_f64 weights, datamunge_cvec_f64 trials, const datamunge_stats_GLMOptions* options,
    datamunge_stats_GLMResult* out);

/** @brief Inputs and outputs for optional pointwise confidence limits of predicted means.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMMeanInterval interval = {.level = .95};
 *  @endcode
 *  @see datamunge_stats_glm_predict */
typedef struct datamunge_stats_GLMMeanInterval {
  datamunge_cmat_f64 information_inverse; /**< Unscaled inverse information. */
  double dispersion;                      /**< Residual dispersion of the fitted model. */
  size_t df;                             /**< Residual degrees of freedom. */
  double level;                          /**< Confidence level in (0, 1). */
  datamunge_vec_f64 se;                  /**< Receives delta-method response-scale standard errors. */
  datamunge_vec_f64 lower;               /**< Receives lower response-scale bounds. */
  datamunge_vec_f64 upper;               /**< Receives upper response-scale bounds. */
} datamunge_stats_GLMMeanInterval;

/** @brief Predicts means from an already prepared numeric design.
 *  @param design Finite query rows with the same columns as the fitted design.
 *  @param coefficients Fitted coefficients aligned to columns.
 *  @param family Response family.
 *  @param link Binomial link.
 *  @param means Receives predicted means in query row order.
 *  @param interval Optional fitted information and output views for pointwise mean intervals, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid view or link domain,
 *  DATAMUNGE_NO_MEMORY, or a reference distribution error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2}, beta[] = {3};
 *  double means[2];
 *  datamunge_stats_glm_predict(datamunge_cmat_f64_of(x, 2, 1), datamunge_cvec_f64_of(beta, 1),
 *      DATAMUNGE_STATS_GLM_GAUSSIAN, DATAMUNGE_STATS_GLM_LOGIT, datamunge_vec_f64_of(means, 2), NULL);
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_predict(datamunge_cmat_f64 design, datamunge_cvec_f64 coefficients,
    datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link, datamunge_vec_f64 means,
    const datamunge_stats_GLMMeanInterval* interval);

/** @brief Predicts from a formula frame and aligns results to all its rows.
 *  This uses the training design and validates its recorded categorical levels before evaluating
 *  new observations. Missing predictor rows receive NaN in every output.
 *  @param design Resolved training design.
 *  @param frame Borrowed complete query frame, without a required response column.
 *  @param coefficients Fitted coefficients.
 *  @param family Response family.
 *  @param link Binomial link.
 *  @param means Writable view of frame->nrows values.
 *  @param interval Optional information and distinct output views of frame->nrows values, or NULL.
 *  @return Formula, shape, domain, or distribution status. Outputs are written only on success.
 *  @par Example
 *  @code
 *  const double beta = 2.5;
 *  double means[2];
 *  const datamunge_stats_FormulaFrame frame = {2, 0, NULL, NULL, 0};
 *  const datamunge_stats_DesignInfo design = {.has_intercept = 1};
 *  datamunge_stats_glm_predict_formula(&design, &frame, datamunge_cvec_f64_of(&beta, 1),
 *      DATAMUNGE_STATS_GLM_GAUSSIAN, DATAMUNGE_STATS_GLM_LOGIT, datamunge_vec_f64_of(means, 2), NULL);
 *  @endcode
 *  @see datamunge_stats_glm_fit_formula */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_predict_formula(const datamunge_stats_DesignInfo* design,
    const datamunge_stats_FormulaFrame* frame, datamunge_cvec_f64 coefficients, datamunge_stats_GLMFamily family,
    datamunge_stats_GLMBinomialLink link, datamunge_vec_f64 means, const datamunge_stats_GLMMeanInterval* interval);

/** @brief Scores a binomial formula fit on rows with a known binary response and complete predictors.
 *  @param design Resolved training design.
 *  @param frame Borrowed complete query frame with a numeric response.
 *  @param coefficients Fitted coefficients.
 *  @param link Fitted binomial link.
 *  @param threshold Classify fitted means greater than or equal to this threshold as one.
 *  @param count Receives the number of scored rows.
 *  @param scores Receives accuracy, Brier score and log loss in that order.
 *  @return DATAMUNGE_OK, a formula or prediction error, or DATAMUNGE_INVALID_ARGUMENT for invalid
 *  thresholds or responses.
 *  @par Example
 *  @code
 *  const double y[] = {0, 1}, beta = 0;
 *  const datamunge_text names[] = {datamunge_text_of("y")};
 *  const datamunge_dstruct_ColumnView columns[] = {{0, 2, y, NULL, NULL}};
 *  const datamunge_stats_FormulaFrame frame = {2, 1, names, columns, 0};
 *  const datamunge_stats_DesignInfo design = {.response_name = names[0], .has_intercept = 1};
 *  size_t count;
 *  double scores[3];
 *  datamunge_stats_glm_binomial_score_formula(&design, &frame, datamunge_cvec_f64_of(&beta, 1),
 *      DATAMUNGE_STATS_GLM_LOGIT, .5, &count, scores);
 *  @endcode
 *  @see datamunge_stats_glm_predict_formula */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_binomial_score_formula(const datamunge_stats_DesignInfo* design,
    const datamunge_stats_FormulaFrame* frame, datamunge_cvec_f64 coefficients, datamunge_stats_GLMBinomialLink link,
    double threshold, size_t* count, double scores[3]);

/** @brief Computes two-sided confidence limits for fitted coefficients.
 *  @param coefficients Coefficient estimates.
 *  @param se Standard errors.
 *  @param family Response family, determining whether normal or Student t reference is used.
 *  @param df Residual degrees of freedom for estimated-dispersion families.
 *  @param level Confidence level in (0, 1).
 *  @param lower Receives lower limits.
 *  @param upper Receives upper limits.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a reference distribution error.
 *  @par Example
 *  @code
 *  double beta = 3, se = .2, lo, hi;
 *  datamunge_stats_glm_coefficient_intervals(datamunge_cvec_f64_of(&beta, 1), datamunge_cvec_f64_of(&se, 1),
 *      DATAMUNGE_STATS_GLM_GAUSSIAN, 20, .95, datamunge_vec_f64_of(&lo, 1), datamunge_vec_f64_of(&hi, 1));
 *  @endcode
 *  @see datamunge_stats_glm_predict */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_coefficient_intervals(datamunge_cvec_f64 coefficients,
    datamunge_cvec_f64 se, datamunge_stats_GLMFamily family, size_t df, double level,
    datamunge_vec_f64 lower, datamunge_vec_f64 upper);

/** @brief Mutable views receiving an initial or later IRLS working state.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMWorkingState state = {0};
 *  @endcode
 *  @see datamunge_stats_glm_working_state */
typedef struct datamunge_stats_GLMWorkingState {
  datamunge_vec_f64 mu;     /**< Response-scale mean. */
  datamunge_vec_f64 eta;    /**< Linear predictor. */
  datamunge_vec_f64 weight; /**< IRLS working weight. */
  datamunge_vec_f64 z;      /**< Working response. */
} datamunge_stats_GLMWorkingState;

/** @brief Reconstructs the working state for an accepted iteration or the initial iteration.
 *  @param design Design matrix used in fitting.
 *  @param response Prepared outcomes, with success proportions for grouped data.
 *  @param prior Effective weights including trial counts, or empty for unit weights.
 *  @param coefficients Previous coefficients, or empty to use family starting means.
 *  @param family Response family.
 *  @param link Binomial link.
 *  @param out Mutable views sized to the design rows; outputs and inputs must not overlap.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid view shapes, or a link status.
 *  @par Example
 *  @code
 *  const double x[] = {1}, y[] = {1};
 *  double mu, eta, weight, z;
 *  datamunge_stats_GLMWorkingState state = {datamunge_vec_f64_of(&mu, 1), datamunge_vec_f64_of(&eta, 1),
 *      datamunge_vec_f64_of(&weight, 1), datamunge_vec_f64_of(&z, 1)};
 *  datamunge_stats_glm_working_state(datamunge_cmat_f64_of(x, 1, 1), datamunge_cvec_f64_of(y, 1),
 *      (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, DATAMUNGE_STATS_GLM_BINOMIAL, DATAMUNGE_STATS_GLM_LOGIT, state);
 *  @endcode
 *  @see datamunge_stats_glm_fit */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_working_state(datamunge_cmat_f64 design, datamunge_cvec_f64 response,
    datamunge_cvec_f64 prior, datamunge_cvec_f64 coefficients, datamunge_stats_GLMFamily family,
    datamunge_stats_GLMBinomialLink link, datamunge_stats_GLMWorkingState out);

/** @brief Scores binary responses with accuracy, Brier score and log loss.
 *  @param response Observed binary outcomes.
 *  @param probability Fitted probabilities aligned to response.
 *  @param threshold Classification threshold in (0, 1).
 *  @param out Receives accuracy, Brier score and log loss, in that order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Empty input returns NaN scores.
 *  @par Example
 *  @code
 *  const double y[] = {0, 1}, p[] = {.2, .8};
 *  double scores[3];
 *  datamunge_stats_glm_binomial_score(datamunge_cvec_f64_of(y, 2), datamunge_cvec_f64_of(p, 2), .5, scores);
 *  @endcode
 *  @see datamunge_stats_glm_predict */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_binomial_score(datamunge_cvec_f64 response,
    datamunge_cvec_f64 probability, double threshold, double out[3]);

DATAMUNGE_C_END

#endif
