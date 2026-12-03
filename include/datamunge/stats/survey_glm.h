/** @file survey_glm.h
 *  @brief Design-based generalized linear models (svyglm): pseudo-maximum-likelihood IRLS with
 *         linearization sandwich covariance, and Wald tests of coefficient subsets.
 *
 *  C++: datamunge/stats/survey_glm.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVEY_GLM_H
#define DATAMUNGE_STATS_SURVEY_GLM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/survey.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Family with its canonical link. */
typedef enum datamunge_stats_SurveyGlmFamily {
  DATAMUNGE_STATS_SURVEY_GLM_GAUSSIAN = 0, /**< Identity link. */
  DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL = 1, /**< Logit link; responses in [0, 1]. */
  DATAMUNGE_STATS_SURVEY_GLM_POISSON = 2   /**< Log link; nonnegative responses. */
} datamunge_stats_SurveyGlmFamily;

/** @brief Fitting controls (C++ SurveyGlmOptions). */
typedef struct datamunge_stats_SurveyGlmOptions {
  datamunge_stats_SurveyGlmFamily family; /**< Family (default gaussian). */
  const bool* domain;                     /**< Domain flags (borrowed), or NULL for all units. */
  size_t domain_size;                     /**< 0 or the number of units. */
  size_t max_iterations;                  /**< IRLS limit (default 50). */
  double tolerance;                       /**< Relative deviance change (default 1e-10). */
} datamunge_stats_SurveyGlmOptions;

/** @brief Fit (C++ SurveyGlmFit); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_SurveyGlmFit {
  size_t p;                       /**< Number of coefficients. */
  double* coefficients;           /**< Pseudo-ML estimates. */
  double* standard_errors;        /**< Design-based standard errors. */
  double* covariance;             /**< p x p row-major sandwich covariance. */
  double* t_values;               /**< Estimate over standard error. */
  double* p_values;               /**< Two-sided t p-values (NaN without residual df). */
  double* lower;                  /**< Lower t confidence limits. */
  double* upper;                  /**< Upper t confidence limits. */
  double* model_standard_errors;  /**< Model-based standard errors (glm convention). */
  double* design_effects;         /**< (design SE / model SE)^2. */
  size_t n;                       /**< Number of units. */
  double* fitted;                 /**< Fitted means for every unit. */
  double df_residual;             /**< Design df + 1 - p. */
  size_t iterations;              /**< IRLS iterations. */
  int converged;                  /**< Whether the deviance converged. */
} datamunge_stats_SurveyGlmFit;

/** @brief Wald test of a coefficient subset (C++ SurveyGlmWald). */
typedef struct datamunge_stats_SurveyGlmWald {
  double chi_square; /**< b' V^{-1} b. */
  double statistic;  /**< chi_square / df1. */
  double df1;        /**< Number of tested coefficients. */
  double df2;        /**< Residual design degrees of freedom. */
  double p_value;    /**< Upper-tail F p-value. */
} datamunge_stats_SurveyGlmWald;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_SurveyGlmOptions datamunge_stats_SurveyGlmOptions_default(void);
/** @brief Releases the fit arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_SurveyGlmFit_clear(datamunge_stats_SurveyGlmFit* fit);

/** @brief Fits a design-weighted GLM.
 *  @param x n x p model matrix.
 *  @param y n responses.
 *  @param options Controls, or NULL for the defaults.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (singular information), NO_MEMORY or a survey or
 *          distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_survey_glm(const datamunge_stats_SurveyDesign* design,
                                                                datamunge_cmat_f64 x, const double* y, size_t n,
                                                                const datamunge_stats_SurveyGlmOptions* options,
                                                                datamunge_stats_SurveyGlmFit* out);

/** @brief Wald F test that the indexed coefficients are zero.
 *  @param coefficients p estimates.
 *  @param covariance p x p covariance.
 *  @param df_residual Residual design degrees of freedom (positive).
 *  @param indices k distinct coefficient indices.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, RUNTIME_ERROR (singular block) or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_glm_wald_test(const double* coefficients, size_t p,
                                                                      datamunge_cmat_f64 covariance,
                                                                      double df_residual, const size_t* indices,
                                                                      size_t k, datamunge_stats_SurveyGlmWald* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVEY_GLM_H */
