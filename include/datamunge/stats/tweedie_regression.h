/** @file tweedie_regression.h
 *  @brief Compound Poisson-gamma (Tweedie, 1 < p < 2) regression with a log link, fitted by
 *         profiling the dispersion and the variance power.
 *
 *  C++: datamunge/stats/tweedie_regression.hpp wraps this API.
 *
 *  Reference: P. K. Dunn and G. K. Smyth (2005), Series evaluation of Tweedie exponential
 *  dispersion model densities, Statistics and Computing 15, 267-280.
 */
#ifndef DATAMUNGE_STATS_TWEEDIE_REGRESSION_H
#define DATAMUNGE_STATS_TWEEDIE_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Outcome (C++ TweedieRegressionStatus). */
typedef enum datamunge_stats_TweedieRegressionStatus {
  DATAMUNGE_STATS_TWEEDIE_CONVERGED = 0,        /**< Regular information at the selected fit. */
  DATAMUNGE_STATS_TWEEDIE_POWER_BOUNDARY = 1,   /**< Power at a search bound; conditional covariance. */
  DATAMUNGE_STATS_TWEEDIE_NUMERICAL_FAILURE = 2 /**< Dispersion search or covariance unresolved. */
} datamunge_stats_TweedieRegressionStatus;

/** @brief Options (C++ TweedieRegressionOptions). */
typedef struct datamunge_stats_TweedieRegressionOptions {
  double minimum_power;  /**< Lower power bound, > 1 (default 1.01). */
  double maximum_power;  /**< Upper power bound, < 2 (default 1.99); equal bounds fix the power. */
  const double* offset;  /**< Log-scale mean offsets (NULL / 0 for none). */
  size_t offset_size;    /**< Number of offsets. */
  const double* weights; /**< Case weights (NULL / 0 for unit weights). */
  size_t weights_size;   /**< Number of weights. */
} datamunge_stats_TweedieRegressionOptions;

/** @brief One point of the power profile (C++ TweedieProfilePoint). */
typedef struct datamunge_stats_TweedieProfilePoint {
  double power;          /**< Fixed variance power. */
  double dispersion;     /**< Estimated dispersion. */
  double log_likelihood; /**< Weighted log likelihood. */
} datamunge_stats_TweedieProfilePoint;

/** @brief Fit (C++ TweedieRegressionResult). Arrays are library-allocated; release them with
 *         datamunge_stats_TweedieRegressionResult_clear(). */
typedef struct datamunge_stats_TweedieRegressionResult {
  double* coefficients;   /**< p log-mean coefficients. */
  size_t p;               /**< Number of coefficients. */
  double dispersion;      /**< Dispersion phi. */
  double power;           /**< Variance power. */
  double* fitted_mean;    /**< n training means. */
  size_t n;               /**< Rows. */
  double log_likelihood;  /**< Weighted log likelihood. */
  double* covariance;     /**< covariance_size^2 row-major (coefficients, phi, then an interior power), or NULL. */
  size_t covariance_size; /**< Order of the covariance (0 when absent). */
  datamunge_stats_TweedieProfilePoint* profile; /**< Profile points sorted by power. */
  size_t profile_size;                          /**< Number of profile points. */
  datamunge_stats_TweedieRegressionStatus status; /**< Outcome. */
} datamunge_stats_TweedieRegressionResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_TweedieRegressionOptions datamunge_stats_TweedieRegressionOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_TweedieRegressionResult_clear(datamunge_stats_TweedieRegressionResult* result);

/** @brief Means exp(offset + design coefficients) into @p out (design.rows values).
 *  @param offset Offsets (NULL / 0 for none, else design.rows values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Tweedie regression: incompatible prediction
 *          inputs"); DATAMUNGE_OVERFLOW ("Tweedie regression: result exceeds the finite reporting
 *          range", "Tweedie regression: predicted mean rounds to zero"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_tweedie_regression_predict(const double* coefficients,
                                                                            size_t n_coefficients,
                                                                            datamunge_cmat_f64 design,
                                                                            const double* offset, size_t offset_size,
                                                                            double* out);

/** @brief Fits Tweedie regression of @p response (n nonnegative values, not all zero).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Tweedie regression: invalid response, design,
 *          or options", "... zero design column", "... rank-deficient design"); DATAMUNGE_LENGTH_ERROR
 *          ("Tweedie regression: coefficient matrix exceeds capacity"); DATAMUNGE_RUNTIME_ERROR
 *          ("Tweedie regression: no usable finite profile point"); DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_NO_MEMORY; or an error of the golden-section search. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tweedie_regression(datamunge_cmat_f64 design, const double* response,
                                                                    size_t n_response,
                                                                    const datamunge_stats_TweedieRegressionOptions* options,
                                                                    datamunge_stats_TweedieRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TWEEDIE_REGRESSION_H */
