/** @file polychoric.h
 *  @brief Tetrachoric and polychoric correlations (two-step or full maximum likelihood) with Genz's
 *         bivariate normal distribution function.
 *
 *  C++: datamunge/stats/polychoric.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_POLYCHORIC_H
#define DATAMUNGE_STATS_POLYCHORIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Estimation method. */
typedef enum datamunge_stats_PolychoricEstimator {
  DATAMUNGE_STATS_POLYCHORIC_TWO_STEP = 0,          /**< Marginal thresholds, then rho by ML. */
  DATAMUNGE_STATS_POLYCHORIC_MAXIMUM_LIKELIHOOD = 1 /**< Rho and thresholds jointly by ML. */
} datamunge_stats_PolychoricEstimator;

/** @brief Options (C++ PolychoricOptions; defaults two-step, 0.95, 200, 1e-11). */
typedef struct datamunge_stats_PolychoricOptions {
  datamunge_stats_PolychoricEstimator estimator; /**< Estimator. */
  double confidence;                             /**< Fisher-z Wald interval level. */
  size_t max_iterations;                         /**< Fisher-scoring iterations. */
  double tolerance;                              /**< Step-size tolerance. */
} datamunge_stats_PolychoricOptions;

/** @brief Estimate; threshold arrays are owned (release with _clear()). */
typedef struct datamunge_stats_PolychoricCorrelation {
  double rho;                   /**< Latent correlation. */
  double standard_error;        /**< From the observed information. */
  double lower;                 /**< Lower Wald limit (Fisher-z scale, back-transformed). */
  double upper;                 /**< Upper limit. */
  double* row_thresholds;       /**< r - 1 row thresholds. */
  size_t rows;                  /**< r (nonempty rows). */
  double* column_thresholds;    /**< c - 1 column thresholds. */
  size_t columns;               /**< c (nonempty columns). */
  double* row_threshold_se;     /**< ML only: r - 1 standard errors (NULL for two-step). */
  double* column_threshold_se;  /**< ML only: c - 1 standard errors (NULL for two-step). */
  double log_likelihood;        /**< Multinomial log-likelihood. */
  double chi_square;            /**< Likelihood-ratio test against the saturated table. */
  double df;                    /**< rc - r - c. */
  double p_value;               /**< Upper chi-square tail (NaN when df = 0). */
  double n;                     /**< Total count. */
  size_t iterations;            /**< Iterations used. */
  int converged;                /**< Whether the score fell below tolerance. */
} datamunge_stats_PolychoricCorrelation;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_PolychoricOptions datamunge_stats_PolychoricOptions_default(void);
/** @brief Releases the threshold arrays (NULL allowed). */
DATAMUNGE_C_API void datamunge_stats_PolychoricCorrelation_clear(datamunge_stats_PolychoricCorrelation* r);

/** @brief P(X <= h, Y <= k) for a standard bivariate normal with correlation rho.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT (NaN argument or |rho| > 1). */
DATAMUNGE_C_API datamunge_status datamunge_stats_bivariate_normal_cdf(double h, double k, double rho, double* out);

/** @brief Polychoric correlation of a contingency table given as rows of counts.
 *  @param table Rows (each must have the same length).  @param rows Number of rows.
 *  @param options Options.  @param out Result (release with _clear()).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, a distribution error or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_polychoric_correlation(
    const datamunge_cvec_f64* table, size_t rows, const datamunge_stats_PolychoricOptions* options,
    datamunge_stats_PolychoricCorrelation* out);

/** @brief Polychoric correlation from paired ordinal codes (categories ordered by value).
 *  @return As datamunge_stats_polychoric_correlation(), plus INVALID_ARGUMENT for a length mismatch
 *          or fewer than two categories. */
DATAMUNGE_C_API datamunge_status datamunge_stats_polychoric_correlation_codes(
    const int* x, size_t nx, const int* y, size_t ny, const datamunge_stats_PolychoricOptions* options,
    datamunge_stats_PolychoricCorrelation* out);

/** @brief Tetrachoric correlation of the 2 x 2 table ((a, b), (c, d)).
 *  @return As datamunge_stats_polychoric_correlation(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_tetrachoric_correlation(
    double a, double b, double c, double d, const datamunge_stats_PolychoricOptions* options,
    datamunge_stats_PolychoricCorrelation* out);

/** @brief Pairwise two-step polychoric correlations (default options) of p ordinal columns.
 *  @param columns Column codes.  @param sizes Their lengths.  @param p Number of columns (>= 2).
 *  @param out p x p matrix (unit diagonal).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or a pairwise error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_polychoric_matrix(const int* const* columns, const size_t* sizes,
                                                                   size_t p, datamunge_mat_f64 out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POLYCHORIC_H */
