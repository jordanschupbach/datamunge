/** @file partial_correlation.h
 *  @brief Partial and semipartial (part) correlations from data or a covariance matrix, with
 *         t tests, Fisher-z intervals and optional percentile bootstrap intervals.
 *
 *  C++: datamunge/stats/partial_correlation.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_PARTIAL_CORRELATION_H
#define DATAMUNGE_STATS_PARTIAL_CORRELATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Correlation type used after adjustment. */
typedef enum datamunge_stats_PartialMethod {
  DATAMUNGE_STATS_PARTIAL_PEARSON = 0, /**< Product-moment correlation. */
  DATAMUNGE_STATS_PARTIAL_SPEARMAN = 1 /**< Pearson correlation of average ranks (covariates ranked too). */
} datamunge_stats_PartialMethod;

/** @brief Options (C++ PartialOptions; defaults pearson, 0.95, 0 replicates, seed 1). */
typedef struct datamunge_stats_PartialOptions {
  datamunge_stats_PartialMethod method; /**< Correlation type. */
  double confidence;                    /**< Interval level. */
  size_t bootstrap;                     /**< Percentile bootstrap replicates (0: none). */
  uint64_t seed;                        /**< Bootstrap seed (SplitMix64). */
} datamunge_stats_PartialOptions;

/** @brief An adjusted correlation with its test and intervals (C++ AdjustedCorrelation). */
typedef struct datamunge_stats_AdjustedCorrelation {
  double estimate;        /**< Partial or semipartial correlation. */
  double statistic;       /**< Partial-correlation t statistic. */
  double df;              /**< n - 2 - k. */
  double p_value;         /**< Two-sided t-test p-value. */
  double lower;           /**< Fisher-z lower limit (NaN for semipartial). */
  double upper;           /**< Fisher-z upper limit (NaN for semipartial). */
  double bootstrap_lower; /**< Percentile bootstrap lower limit (NaN without replicates). */
  double bootstrap_upper; /**< Percentile bootstrap upper limit. */
  size_t n;               /**< Observations. */
  size_t covariates;      /**< Number k of covariates. */
} datamunge_stats_AdjustedCorrelation;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_PartialOptions datamunge_stats_PartialOptions_default(void);

/** @brief Partial correlation of x and y given the covariate columns.
 *  @param x First variable.  @param y Second variable.
 *  @param covariates Covariate columns (each of x.size elements).  @param k Their number.
 *  @param options Options.  @param out Result.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (length mismatch, n <= k + 3, confidence, nonfinite
 *          values, collinear covariates, no residual variation); a distribution error; NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_partial_correlation(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
                                                                     const datamunge_cvec_f64* covariates, size_t k,
                                                                     const datamunge_stats_PartialOptions* options,
                                                                     datamunge_stats_AdjustedCorrelation* out);

/** @brief Semipartial correlation: x with the residual of y on the covariates.
 *  @return As datamunge_stats_partial_correlation(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_semipartial_correlation(
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, const datamunge_cvec_f64* covariates, size_t k,
    const datamunge_stats_PartialOptions* options, datamunge_stats_AdjustedCorrelation* out);

/** @brief Pairwise partial and semipartial correlations given all other variables.
 *  @param covariance p x p positive-definite matrix (p >= 2).  @param n Sample size (n > p).
 *  @param partial Receives p x p partial correlations (diagonal 1).
 *  @param partial_p_value Receives p x p p-values (diagonal 0).
 *  @param semipartial Receives p x p semipartial correlations (diagonal 1).
 *  @param semipartial_p_value Receives p x p p-values (diagonal 0).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, a distribution error or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64 covariance, size_t n,
                                                                            datamunge_mat_f64 partial,
                                                                            datamunge_mat_f64 partial_p_value,
                                                                            datamunge_mat_f64 semipartial,
                                                                            datamunge_mat_f64 semipartial_p_value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PARTIAL_CORRELATION_H */
