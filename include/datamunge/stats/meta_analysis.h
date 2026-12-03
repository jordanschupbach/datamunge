/** @file meta_analysis.h
 *  @brief Inverse-variance meta-analysis: common-effect and random-effects pooling, mixed-effects
 *         meta-regression with influence diagnostics, and regression tests for small-study effects.
 *
 *  Effects and variances are (pointer, length) arrays; the moderator matrix is a read-only strided
 *  view. Result structs own library-allocated arrays released by their `_clear` functions. Errors
 *  keep the C++ messages; failures of the distribution functions propagate unchanged.
 *
 *  C++: datamunge/stats/meta_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_META_ANALYSIS_H
#define DATAMUNGE_STATS_META_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A pooled meta-analytic estimate with heterogeneity statistics (release with
 *  datamunge_stats_MetaAnalysis_clear()). */
typedef struct datamunge_stats_MetaAnalysis {
  size_t k;                /**< Number of studies. */
  double estimate;         /**< Pooled effect. */
  double standard_error;   /**< Standard error of the pooled effect. */
  double statistic;        /**< estimate / standard_error. */
  double p_value;          /**< Two-sided p-value for a zero effect. */
  double df;               /**< t degrees of freedom (NaN for normal-based inference). */
  double variance_scale;   /**< Hartung-Knapp factor (1 for Wald). */
  double lower;            /**< Lower confidence limit. */
  double upper;            /**< Upper confidence limit. */
  double* weights;         /**< k normalised study weights. */
  double q;                /**< Cochran's Q. */
  double q_df;             /**< k - 1. */
  double q_p_value;        /**< Chi-squared p-value of Q. */
  double i2;               /**< I^2 in percent. */
  double h2;               /**< H^2. */
  double tau2;             /**< Between-study variance. */
  double tau;              /**< sqrt(tau2). */
  double tau2_lower;       /**< Q-profile lower limit for tau2 (NaN for the common-effect model). */
  double tau2_upper;       /**< Q-profile upper limit for tau2. */
  double prediction_lower; /**< Lower prediction limit. */
  double prediction_upper; /**< Upper prediction limit. */
  size_t iterations;       /**< Iterations of the tau2 estimator. */
  int converged;           /**< Nonzero when the tau2 estimator converged. */
} datamunge_stats_MetaAnalysis;

/** @brief Releases the arrays of @p m and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MetaAnalysis_clear(datamunge_stats_MetaAnalysis* m);

/** @brief Common-effect (inverse-variance) meta-analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("common_effect_meta: need equal-length, nonempty
 *          effects and variances", "...: effects must be finite and variances positive",
 *          "...: confidence must be in (0, 1)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_common_effect_meta(const double* effects, size_t n_effects,
                                                                    const double* variances, size_t n_variances,
                                                                    double confidence,
                                                                    datamunge_stats_MetaAnalysis* out);

/** @brief Estimators of the between-study variance (values of the C++ TauEstimator). */
typedef enum datamunge_stats_TauEstimator {
  DATAMUNGE_STATS_TAU_DERSIMONIAN_LAIRD = 0, /**< Method of moments. */
  DATAMUNGE_STATS_TAU_PAULE_MANDEL = 1,      /**< Generalised Q equal to k - p. */
  DATAMUNGE_STATS_TAU_REML = 2,              /**< Restricted maximum likelihood. */
  DATAMUNGE_STATS_TAU_ML = 3                 /**< Maximum likelihood. */
} datamunge_stats_TauEstimator;

/** @brief Inference for the average effect (values of the C++ MetaInference). */
typedef enum datamunge_stats_MetaInference {
  DATAMUNGE_STATS_META_WALD = 0,                   /**< Normal quantiles. */
  DATAMUNGE_STATS_META_HARTUNG_KNAPP = 1,          /**< Scaled SE, t with k - p df. */
  DATAMUNGE_STATS_META_HARTUNG_KNAPP_TRUNCATED = 2 /**< As Hartung-Knapp with the scale at least 1. */
} datamunge_stats_MetaInference;

/** @brief Options for datamunge_stats_random_effects_meta(). */
typedef struct datamunge_stats_RandomEffectsOptions {
  int estimator;         /**< A datamunge_stats_TauEstimator. */
  double confidence;     /**< Interval coverage. */
  int inference;         /**< A datamunge_stats_MetaInference. */
  int t_prediction;      /**< Nonzero: t with k - 2 df for the prediction interval. */
  size_t max_iterations; /**< Iteration cap of the tau2 estimator. */
  double tolerance;      /**< Convergence threshold on the tau2 update. */
} datamunge_stats_RandomEffectsOptions;

/** @brief Default options (REML, 0.95, Wald, normal prediction, 1000 iterations, 1e-12). */
DATAMUNGE_C_API datamunge_stats_RandomEffectsOptions datamunge_stats_RandomEffectsOptions_default(void);

/** @brief Random-effects meta-analysis y_i ~ N(mu, v_i + tau^2).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (study checks prefixed "random_effects_meta",
 *          "random_effects_meta: need at least two studies (three for a t prediction interval)",
 *          "meta-analysis: the weighted design matrix is singular"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_random_effects_meta(const double* effects, size_t n_effects,
                                                                     const double* variances, size_t n_variances,
                                                                     const datamunge_stats_RandomEffectsOptions* options,
                                                                     datamunge_stats_MetaAnalysis* out);

/** @brief Leave-one-out influence diagnostics (arrays of length count; dfbetas is count x p row-major). */
typedef struct datamunge_stats_MetaInfluence {
  size_t count;                   /**< Number of studies (0 when not computed). */
  size_t p;                       /**< Coefficients per DFBETAS row. */
  double* hat;                    /**< Leverages. */
  double* weight;                 /**< Model weights in percent. */
  double* standardized_residuals; /**< Internally standardised residuals. */
  double* studentized_residuals;  /**< Externally studentised residuals. */
  double* dffits;                 /**< DFFITS. */
  double* cooks_distance;         /**< Cook's distances. */
  double* covariance_ratio;       /**< Covariance ratios. */
  double* tau2_deleted;           /**< Residual tau2 without each study. */
  double* qe_deleted;             /**< QE without each study. */
  double* dfbetas;                /**< count x p DFBETAS. */
  unsigned char* influential;     /**< Nonzero where metafor's rule flags the study. */
} datamunge_stats_MetaInfluence;

/** @brief Result of datamunge_stats_meta_regression() (release with datamunge_stats_MetaRegression_clear()). */
typedef struct datamunge_stats_MetaRegression {
  size_t k;                /**< Number of studies. */
  size_t p;                /**< Number of coefficients. */
  double* coefficients;    /**< p coefficients, intercept first. */
  double* standard_errors; /**< p standard errors. */
  double* statistics;      /**< p z or t statistics. */
  double* p_values;        /**< p two-sided p-values. */
  double* lower;           /**< p lower confidence limits. */
  double* upper;           /**< p upper confidence limits. */
  double* covariance;      /**< p x p covariance (row-major). */
  double df;               /**< k - p under Hartung-Knapp, NaN otherwise. */
  double variance_scale;   /**< Hartung-Knapp factor. */
  double qm;               /**< Omnibus moderator statistic. */
  double qm_df;            /**< Its numerator degrees of freedom. */
  double qm_p_value;       /**< Its p-value. */
  double qe;               /**< Residual heterogeneity statistic. */
  double qe_df;            /**< k - p. */
  double qe_p_value;       /**< Chi-squared p-value of QE. */
  double tau2;             /**< Residual between-study variance. */
  double tau2_lower;       /**< Q-profile lower limit. */
  double tau2_upper;       /**< Q-profile upper limit. */
  double i2;               /**< Residual I^2 in percent. */
  double h2;               /**< Residual H^2. */
  double r2;               /**< Pseudo R^2 in percent. */
  double* fitted;          /**< k fitted values. */
  double* residuals;       /**< k residuals. */
  double* weights;         /**< k normalised weights. */
  size_t iterations;       /**< tau2 estimator iterations. */
  int converged;           /**< Nonzero when the tau2 estimator converged. */
  datamunge_stats_MetaInfluence influence; /**< Diagnostics (count 0 unless requested). */
} datamunge_stats_MetaRegression;

/** @brief Releases the arrays of @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MetaRegression_clear(datamunge_stats_MetaRegression* r);

/** @brief Options for datamunge_stats_meta_regression(). */
typedef struct datamunge_stats_MetaRegressionOptions {
  datamunge_stats_RandomEffectsOptions model; /**< Estimator, inference, confidence, iterations. */
  int influence;                              /**< Nonzero: leave-one-out diagnostics. */
} datamunge_stats_MetaRegressionOptions;

/** @brief Default meta-regression options (default model, no influence diagnostics). */
DATAMUNGE_C_API datamunge_stats_MetaRegressionOptions datamunge_stats_MetaRegressionOptions_default(void);

/** @brief Mixed-effects meta-regression with an intercept and the k x m @p moderators.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (study checks prefixed "meta_regression",
 *          "meta_regression: need a k x m moderator matrix with m >= 1 and k > m + 1",
 *          "meta_regression: moderators must be finite", "meta_regression: a moderator is constant",
 *          "meta_regression: influence diagnostics need k > p + 1", "meta-analysis: the weighted design
 *          matrix is singular"); DATAMUNGE_RUNTIME_ERROR (a non-positive-definite coefficient covariance
 *          in the QM test or Cook's distance); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_meta_regression(const double* effects, size_t n_effects,
                                                                 const double* variances, size_t n_variances,
                                                                 datamunge_cmat_f64 moderators,
                                                                 const datamunge_stats_MetaRegressionOptions* options,
                                                                 datamunge_stats_MetaRegression* out);

/** @brief Predictor in tests for small-study effects (values of the C++ SmallStudyPredictor). */
typedef enum datamunge_stats_SmallStudyPredictor {
  DATAMUNGE_STATS_SMALL_STUDY_STANDARD_ERROR = 0,          /**< sqrt(v_i) (Egger). */
  DATAMUNGE_STATS_SMALL_STUDY_VARIANCE = 1,                /**< v_i. */
  DATAMUNGE_STATS_SMALL_STUDY_SAMPLE_SIZE = 2,             /**< n_i. */
  DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SAMPLE_SIZE = 3,     /**< 1/n_i (Peters). */
  DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SQRT_SAMPLE_SIZE = 4 /**< 1/sqrt(n_i). */
} datamunge_stats_SmallStudyPredictor;

/** @brief Regression model of small-study tests (values of the C++ SmallStudyModel). */
typedef enum datamunge_stats_SmallStudyModel {
  DATAMUNGE_STATS_SMALL_STUDY_WEIGHTED_REGRESSION = 0, /**< WLS with multiplicative dispersion. */
  DATAMUNGE_STATS_SMALL_STUDY_RANDOM_EFFECTS = 1       /**< Mixed-effects meta-regression. */
} datamunge_stats_SmallStudyModel;

/** @brief Options for datamunge_stats_egger_test() (sample sizes are borrowed). */
typedef struct datamunge_stats_EggerOptions {
  int predictor;                 /**< A datamunge_stats_SmallStudyPredictor. */
  int model;                     /**< A datamunge_stats_SmallStudyModel. */
  const double* sample_sizes;    /**< Study sizes (sample-size predictors). */
  size_t sample_size_count;      /**< Number of sample sizes. */
  int inverse_variance_weights;  /**< Weighted regression: nonzero for 1/v_i weights. */
  datamunge_stats_RandomEffectsOptions random_effects; /**< Random-effects model and confidence. */
} datamunge_stats_EggerOptions;

/** @brief Default Egger options (standard error, weighted regression, inverse-variance weights). */
DATAMUNGE_C_API datamunge_stats_EggerOptions datamunge_stats_EggerOptions_default(void);

/** @brief Result of datamunge_stats_egger_test(). */
typedef struct datamunge_stats_EggerTest {
  double slope;          /**< Coefficient of the predictor. */
  double slope_se;       /**< Its standard error. */
  double statistic;      /**< slope / slope_se. */
  double df;             /**< t degrees of freedom, NaN for z. */
  double p_value;        /**< Two-sided p-value. */
  double limit_estimate; /**< Intercept (effect of an infinitely precise study). */
  double limit_se;       /**< Its standard error. */
  double limit_lower;    /**< Lower confidence limit of the limit estimate. */
  double limit_upper;    /**< Upper confidence limit. */
  double dispersion;     /**< Residual variance multiplier (1 for random effects). */
  double tau2;           /**< Residual tau2 (0 for the weighted regression). */
} datamunge_stats_EggerTest;

/** @brief Regression test for funnel-plot asymmetry.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (study checks prefixed "egger_test",
 *          "egger_test: need at least three studies", "egger_test: sample-size predictors need k
 *          positive sample sizes", "egger_test: the predictor is constant", or a meta_regression
 *          error for the random-effects model); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_egger_test(const double* effects, size_t n_effects,
                                                            const double* variances, size_t n_variances,
                                                            const datamunge_stats_EggerOptions* options,
                                                            datamunge_stats_EggerTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_META_ANALYSIS_H */
