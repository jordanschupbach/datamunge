/** @file mixed_model_inference.h
 *  @brief Small-sample fixed-effect F tests for Gaussian variance-component (REML) fits:
 *         Satterthwaite and Kenward-Roger denominator degrees of freedom.
 *
 *  All working matrices are long double and use the dense C kernels (dense_matrix.h,
 *  decompositions.h), so results match the C++ implementation bit for bit.
 *  C++: datamunge/stats/mixed_model_inference.hpp (mixed_model_contrast_test) wraps this API.
 */
#ifndef DATAMUNGE_STATS_MIXED_MODEL_INFERENCE_H
#define DATAMUNGE_STATS_MIXED_MODEL_INFERENCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/variance_components.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Denominator degrees-of-freedom approximation (C++ MixedModelDF). */
typedef enum datamunge_stats_MixedModelDF {
  DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE = 0, /**< Delta-method moment matching, observed information. */
  DATAMUNGE_STATS_MIXED_MODEL_DF_KENWARD_ROGER = 1  /**< Expected information, adjusted covariance, scaled F. */
} datamunge_stats_MixedModelDF;

/** @brief The parts of a variance-components fit the test reads (borrowed arrays). */
typedef struct datamunge_stats_MixedModelFitView {
  const double* coefficients;  /**< Fixed effects. */
  size_t coefficient_count;    /**< Their number. */
  size_t fitted_count;         /**< Number of fitted values. */
  const double* variances;     /**< Random-effect variances per block. */
  size_t variance_count;       /**< Their number. */
  const size_t* effect_sizes;  /**< Number of random effects in each block. */
  size_t effect_count;         /**< Number of effect blocks. */
  double residual_variance;    /**< Residual variance. */
  int status;                  /**< A datamunge_stats_VarianceComponentsStatus. */
  int reml;                    /**< Nonzero for a REML fit. */
} datamunge_stats_MixedModelFitView;

/** @brief F test result (C++ MixedModelContrastTest). */
typedef struct datamunge_stats_MixedModelContrastTest {
  double* covariance;    /**< p x p row-major fixed-effect covariance used (datamunge_free). */
  size_t p;              /**< Its order. */
  double statistic;      /**< F statistic including any Kenward-Roger scaling. */
  size_t numerator_df;   /**< Number of contrast rows. */
  double denominator_df; /**< Denominator degrees of freedom (may be +inf). */
  double scale;          /**< Multiplier of the Wald F statistic. */
  double p_value;        /**< Upper-tail probability. */
} datamunge_stats_MixedModelContrastTest;

/** @brief A view of a C fit (blocks variances and effect blocks). */
DATAMUNGE_C_API datamunge_stats_MixedModelFitView
datamunge_stats_MixedModelFitView_of(const datamunge_stats_VarianceComponentsFit* fit);

/** @brief Releases the covariance of @p test and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_MixedModelContrastTest_free(datamunge_stats_MixedModelContrastTest* test);

/** @brief Tests contrast * beta = null_value with Satterthwaite or Kenward-Roger inference.
 *  @param fit Converged (or boundary) REML fit.
 *  @param design Original n x p fixed-effect design.
 *  @param response Original response (@p response_size values).
 *  @param random_designs Original random-effect designs in fit order (@p random_count).
 *  @param contrast q x p full-row-rank contrast.
 *  @param method A datamunge_stats_MixedModelDF.
 *  @param null_value Hypothesized values (@p null_count: 0 for zero, else q).
 *  @param out Receives the test (release with _free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mixed-model inference: invalid training data,
 *          contrast, or REML fit", "mixed-model inference: zero contrast row", "mixed-model
 *          inference: contrast rows must be independent", "mixed-model inference: invalid
 *          random-effect design or variance"); DATAMUNGE_LENGTH_ERROR ("mixed-model inference:
 *          dense working matrices exceed storage capacity"); DATAMUNGE_RUNTIME_ERROR (singular or
 *          ill-conditioned covariance or information, invalid moments or F statistic);
 *          DATAMUNGE_OVERFLOW ("mixed-model inference: result exceeds finite reporting range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mixed_model_contrast_test(
    const datamunge_stats_MixedModelFitView* fit, datamunge_cmat_f64 design, const double* response,
    size_t response_size, const datamunge_cmat_f64* random_designs, size_t random_count, datamunge_cmat_f64 contrast,
    int method, const double* null_value, size_t null_count, datamunge_stats_MixedModelContrastTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MIXED_MODEL_INFERENCE_H */
