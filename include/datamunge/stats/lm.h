/** @file lm.h
 *  @brief Numerical core of the linear model (R's lm): least-squares fit with inference and
 *         influence diagnostics, sequential ANOVA, intervals, predictions, likelihood criteria,
 *         nested-model F tests, the printed summary and the four diagnostic plots.
 *
 *  The C++ class stats::LM (datamunge/stats/lm.hpp) wraps this API: formula parsing, DataFrame
 *  model frames, term labels, the 2 x 2 diagnostic layout and file output stay in C++.
 *
 *  A design is dense (row-major) or CSR. Fits use the Householder-QR (dense) or conjugate-gradient
 *  (sparse) regressions of linalg/regression.h.
 */
#ifndef DATAMUNGE_STATS_LM_H
#define DATAMUNGE_STATS_LM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/linalg/solvers.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Interval type of datamunge_stats_lm_predict() (C++ `PredictionInterval`). */
typedef enum datamunge_stats_PredictionInterval {
  DATAMUNGE_STATS_PREDICTION_INTERVAL_NONE = 0,       /**< Point predictions only. */
  DATAMUNGE_STATS_PREDICTION_INTERVAL_CONFIDENCE = 1, /**< Interval for the mean response. */
  DATAMUNGE_STATS_PREDICTION_INTERVAL_PREDICTION = 2  /**< Interval for a new observation. */
} datamunge_stats_PredictionInterval;

/** @brief Borrowed n x p design: dense row-major when @p dense is not NULL, otherwise CSR. */
typedef struct datamunge_stats_LmDesign {
  size_t rows;           /**< Observations n. */
  size_t cols;           /**< Coefficients p. */
  const double* dense;   /**< Row-major n x p values, or NULL for CSR. */
  const size_t* row_ptr; /**< CSR row pointers (n + 1), when dense is NULL. */
  const size_t* col_idx; /**< CSR column indices. */
  const double* values;  /**< CSR values. */
} datamunge_stats_LmDesign;

/** @brief A fitted linear model; every array is owned (release with datamunge_stats_LmFit_free()). */
typedef struct datamunge_stats_LmFit {
  size_t observations;           /**< Fitted rows n. */
  size_t rank;                   /**< Coefficients p. */
  size_t degrees_of_freedom;     /**< n - p. */
  double* coefficients;          /**< p estimates. */
  double* standard_errors;       /**< p standard errors. */
  double* t_values;              /**< p t statistics (infinity for a zero standard error). */
  double* p_values;              /**< p two-sided p-values. */
  double* covariance;            /**< p x p row-major sigma^2 (X'WX)^-1. */
  double* xtx_inverse;           /**< p x p row-major (X'WX)^-1. */
  double* fitted;                /**< n fitted values (unweighted). */
  double* residuals;             /**< n residuals y - fitted (unweighted). */
  double* leverage;              /**< n hat-matrix diagonal entries. */
  double* standardized_residuals; /**< n internally studentized residuals. */
  double* studentized_residuals; /**< n externally studentized residuals. */
  double* cooks_distance;        /**< n Cook's distances. */
  double r_squared;              /**< R^2 about the weighted mean (or 0 without intercept). */
  double adjusted_r_squared;     /**< Adjusted R^2. */
  double sigma;                  /**< Residual standard error. */
  double sigma2;                 /**< RSS / (n - p). */
  double f_statistic;            /**< Overall F statistic (NaN if undefined). */
  double f_p_value;              /**< Its upper-tail p-value (NaN if undefined). */
} datamunge_stats_LmFit;

/** @brief One sequential ANOVA row (C++ `AnovaRow` without the term label). */
typedef struct datamunge_stats_AnovaRow {
  size_t degrees_of_freedom; /**< Tested coefficients (residual df on the last row). */
  double sum_sq;             /**< Sequential sum of squares (RSS on the last row). */
  double mean_sq;            /**< sum_sq / df. */
  double f_value;            /**< mean_sq / sigma^2 (0 on the last row). */
  double p_value;            /**< Upper F tail (0 on the last row). */
} datamunge_stats_AnovaRow;

/** @brief F test of a reduced model nested in a full one (C++ `NestedAnova`). */
typedef struct datamunge_stats_NestedAnova {
  size_t reduced_df;  /**< Residual df of the smaller model. */
  size_t full_df;     /**< Residual df of the larger model. */
  double reduced_rss; /**< RSS of the smaller model. */
  double full_rss;    /**< RSS of the larger model. */
  size_t df;          /**< reduced_df - full_df. */
  double sum_sq;      /**< reduced_rss - full_rss. */
  double f_value;     /**< (sum_sq / df) / (full_rss / full_df). */
  double p_value;     /**< Upper F tail. */
} datamunge_stats_NestedAnova;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_LmFit_free(datamunge_stats_LmFit* fit);

/** @brief Fits y on the design and computes inference and influence diagnostics.
 *  @param design Fit design (already multiplied by sqrt(weights) when weighted).
 *  @param response Fit response (likewise weighted), design->rows values.
 *  @param y Raw response used for residuals and R^2.
 *  @param weights Case weights (design->rows values) or NULL for OLS.
 *  @param raw_dense Unweighted row-major design for the fitted values, or NULL to take the
 *         regression's fitted values.
 *  @param has_intercept Nonzero when column 0 is the intercept (R^2 about the mean, F df).
 *  @param solver CG tolerance and iteration limit (sparse designs).
 *  @param use_jacobi Nonzero for Jacobi-preconditioned CG (sparse designs).
 *  @param out Receives the fit.
 *  @return DATAMUNGE_OK, the regression errors (DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR),
 *          DATAMUNGE_RUNTIME_ERROR ("LM: X^T X is not positive definite") for a perfect fit with a
 *          singular Gram matrix, distribution errors, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_fit(const datamunge_stats_LmDesign* design, const double* response,
                                                       const double* y, const double* weights,
                                                       const double* raw_dense, int has_intercept,
                                                       datamunge_linalg_SolverOptions solver, int use_jacobi,
                                                       datamunge_stats_LmFit* out);

/** @brief Sequential (type I) ANOVA: refits the leading column prefixes term by term.
 *  @param design Fit design.  @param response Fit response.  @param has_intercept Intercept in column 0.
 *  @param group_sizes Columns of each term, in design order.  @param ngroups Number of terms.
 *  @param sigma2 Residual variance of the full model.  @param residual_df Its residual df.
 *  @param solver CG options (sparse).  @param use_jacobi Jacobi preconditioning (sparse).
 *  @param out Receives ngroups + 1 rows (the last is the residual row; caller buffer).
 *  @return DATAMUNGE_OK, the regression and distribution errors, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_anova(const datamunge_stats_LmDesign* design,
                                                         const double* response, int has_intercept,
                                                         const size_t* group_sizes, size_t ngroups, double sigma2,
                                                         size_t residual_df, datamunge_linalg_SolverOptions solver,
                                                         int use_jacobi, datamunge_stats_AnovaRow* out);

/** @brief Student-t confidence intervals estimate +/- t_{1-(1-level)/2, df} se.
 *  @param coefficients Estimates.  @param standard_errors Their standard errors.  @param p Count.
 *  @param df Residual df.  @param level Confidence level.
 *  @param lower Receives p lower bounds.  @param upper Receives p upper bounds.
 *  @return DATAMUNGE_OK or the student_t_quantile() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_confidence_intervals(const double* coefficients,
                                                                        const double* standard_errors, size_t p,
                                                                        size_t df, double level, double* lower,
                                                                        double* upper);

/** @brief Predictions x0'b at the rows of @p x (m x p row-major) with optional intervals.
 *  @param x New design rows.  @param m Rows.  @param p Coefficients.  @param coefficients Estimates.
 *  @param xtx_inverse p x p (X'WX)^-1.  @param sigma2 Residual variance.  @param df Residual df.
 *  @param interval Interval type.  @param level Confidence level.
 *  @param fit Receives m fits.  @param se Receives m standard errors (unless NONE; may be NULL then).
 *  @param lower Receives m lower bounds (unless NONE).  @param upper Receives m upper bounds (unless NONE).
 *  @return DATAMUNGE_OK or the student_t_quantile() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_predict(const double* x, size_t m, size_t p,
                                                           const double* coefficients, const double* xtx_inverse,
                                                           double sigma2, size_t df,
                                                           datamunge_stats_PredictionInterval interval, double level,
                                                           double* fit, double* se, double* lower, double* upper);

/** @brief Predictions of a matrix-fitted model at dense rows (intercept added when @p has_intercept).
 *  @param x m x k row-major predictors.  @param m Rows.  @param k Predictor columns.
 *  @param coefficients k + has_intercept estimates.  @param has_intercept Intercept flag.
 *  @param out Receives m predictions.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("LM: prediction values must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_predict_dense(const double* x, size_t m, size_t k,
                                                                 const double* coefficients, int has_intercept,
                                                                 double* out);

/** @brief Predictions of a matrix-fitted model at CSR rows (see datamunge_stats_lm_predict_dense()).
 *  @param row_ptr m + 1 row pointers.  @param col_idx Column indices.  @param values Values.
 *  @param m Rows.  @param coefficients Estimates.  @param has_intercept Intercept flag.
 *  @param out Receives m predictions.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("LM: prediction values must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_predict_sparse(const size_t* row_ptr, const size_t* col_idx,
                                                                  const double* values, size_t m,
                                                                  const double* coefficients, int has_intercept,
                                                                  double* out);

/** @brief Gaussian log likelihood at the ML variance RSS / n, with the weights' Jacobian term.
 *  @param weights Case weights or NULL.  @param nweights Their count (0 for OLS).
 *  @param n Observations.  @param rss Residual sum of squares.  @return The log likelihood. */
DATAMUNGE_C_API double datamunge_stats_lm_log_likelihood(const double* weights, size_t nweights, size_t n,
                                                        double rss);

/** @brief Akaike criterion -2 logLik + 2 (rank + 1).  @param log_likelihood logLik.  @param rank p.
 *  @return The AIC. */
DATAMUNGE_C_API double datamunge_stats_lm_aic(double log_likelihood, size_t rank);

/** @brief Bayesian criterion -2 logLik + log(n) (rank + 1).  @param log_likelihood logLik.
 *  @param n Observations.  @param rank p.  @return The BIC. */
DATAMUNGE_C_API double datamunge_stats_lm_bic(double log_likelihood, size_t n, size_t rank);

/** @brief F test of nested models (R's anova(reduced, full)).
 *  @param reduced_n Rows of the reduced fit.  @param reduced_df Its residual df.  @param reduced_rss Its RSS.
 *  @param full_n Rows of the full fit.  @param full_df Its residual df.  @param full_rss Its RSS.
 *  @param out Receives the test.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("anova: the models were fit to different numbers of
 *          rows", "anova: the full model must have fewer residual degrees of freedom") or the f_cdf() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_nested_anova(size_t reduced_n, size_t reduced_df,
                                                                double reduced_rss, size_t full_n, size_t full_df,
                                                                double full_rss, datamunge_stats_NestedAnova* out);

/** @brief R-style printed summary (call, residual quantiles, coefficient table, fit statistics).
 *  @param formula Formula text.  @param names p coefficient names.  @param fit The fit.
 *  @param has_intercept Intercept flag (F numerator df).
 *  @param out Receives a library-allocated NUL-terminated text (datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_summary(datamunge_text formula, const datamunge_text* names,
                                                           const datamunge_stats_LmFit* fit, int has_intercept,
                                                           char** out);

/** @brief Residuals against fitted values with a lowess smoother; the three largest |residuals| are
 *         labelled with their 1-based data rows.
 *  @param p Builder.  @param fit The fit.  @param rows Data row of each fitted row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder/lowess error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_plot_residuals_vs_fitted(datamunge_plot_PlotBuilder* p,
                                                                            const datamunge_stats_LmFit* fit,
                                                                            const size_t* rows);

/** @brief Normal Q-Q plot of the standardized residuals (ppoints positions) with R's qqline.
 *  @param p Builder.  @param fit The fit.  @param rows Data row of each fitted row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_plot_normal_qq(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_stats_LmFit* fit,
                                                                  const size_t* rows);

/** @brief sqrt(|standardized residuals|) against fitted values with a lowess smoother.
 *  @param p Builder.  @param fit The fit.  @param rows Data row of each fitted row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder/lowess error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_plot_scale_location(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_stats_LmFit* fit,
                                                                       const size_t* rows);

/** @brief Standardized residuals against leverage with Cook's distance 0.5 and 1 contours.
 *  @param p Builder.  @param fit The fit.  @param rows Data row of each fitted row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_plot_residuals_vs_leverage(datamunge_plot_PlotBuilder* p,
                                                                              const datamunge_stats_LmFit* fit,
                                                                              const size_t* rows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LM_H */
