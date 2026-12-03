/** @file zero_augmented_count.h
 *  @brief Zero-inflated and hurdle Poisson / NB2 count regressions with deterministic starts,
 *         safeguarded BFGS maximization and observed-information covariance.
 *
 *  Designs are scaled column-wise to unit maximum (hurdle count designs over the positive
 *  rows), coefficients are fitted in long double working coordinates from several
 *  deterministic starts (including the zero-probability and Poisson boundaries), and the
 *  strongest likelihood is reported. Covariances come from a fourth-order finite difference of
 *  the analytic score.
 *
 *  C++: datamunge/stats/zero_augmented_count.hpp wraps this API.
 *
 *  References: D. Lambert (1992), Zero-inflated Poisson regression, Technometrics 34(1);
 *  J. Mullahy (1986), Specification and testing of some modified count data models, Journal
 *  of Econometrics 33(3); A. Zeileis, C. Kleiber and S. Jackman (2008), Regression models for
 *  count data in R, JSS 27(8).
 */
#ifndef DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_H
#define DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Count distribution (same order as ZeroAugmentedCountFamily). */
typedef enum datamunge_stats_ZeroAugmentedCountFamily {
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_POISSON,          /**< Variance equal to the mean. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NEGATIVE_BINOMIAL /**< NB2 with estimated overdispersion. */
} datamunge_stats_ZeroAugmentedCountFamily;

/** @brief Zero mechanism (same order as ZeroAugmentedCountModel). */
typedef enum datamunge_stats_ZeroAugmentedCountModel {
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_ZERO_INFLATED, /**< Structural zeros mixed with a count distribution. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_HURDLE         /**< Zero probability with a zero-truncated count. */
} datamunge_stats_ZeroAugmentedCountModel;

/** @brief Fit diagnostic (same order as ZeroAugmentedCountStatus). */
typedef enum datamunge_stats_ZeroAugmentedCountStatus {
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED,         /**< Finite fit with covariance. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_POISSON_BOUNDARY,  /**< An NB2 fit selected zero dispersion. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NO_ZERO_COMPONENT, /**< The zero probability is zero. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_ITERATION_LIMIT,   /**< Score tolerance not reached. */
  DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NUMERICAL_FAILURE  /**< Information or line-search failure. */
} datamunge_stats_ZeroAugmentedCountStatus;

/** @brief Fit options (C++ defaults: Poisson, no offset, no weights, 400, 1e-9). */
typedef struct datamunge_stats_ZeroAugmentedCountOptions {
  datamunge_stats_ZeroAugmentedCountFamily family; /**< Count distribution. */
  const double* offset;                            /**< Log-scale offsets, or NULL. */
  size_t offset_size;                              /**< 0 or n. */
  const double* weights;                           /**< Positive case weights, or NULL. */
  size_t weights_size;                             /**< 0 or n. */
  size_t max_iterations;                           /**< Accepted updates per start (positive). */
  double tolerance;                                /**< Score tolerance in (0, 1). */
} datamunge_stats_ZeroAugmentedCountOptions;

/** @brief Library-owned predictions; release with datamunge_stats_ZeroAugmentedCountPrediction_clear(). */
typedef struct datamunge_stats_ZeroAugmentedCountPrediction {
  size_t n;                           /**< Rows. */
  double* count_mean;                 /**< Untruncated count mean. */
  double* zero_component_probability; /**< Structural-zero (or hurdle zero) probability. */
  double* zero_probability;           /**< Marginal probability of a zero. */
  double* mean;                       /**< Marginal expected count. */
} datamunge_stats_ZeroAugmentedCountPrediction;

/** @brief Library-owned fit; release with datamunge_stats_ZeroAugmentedCountResult_clear(). */
typedef struct datamunge_stats_ZeroAugmentedCountResult {
  datamunge_stats_ZeroAugmentedCountModel model;       /**< Zero mechanism. */
  double* count_coefficients;                          /**< p count coefficients. */
  size_t count_coefficient_count;                      /**< p. */
  double* zero_coefficients;                           /**< Zero coefficients (none at the boundary). */
  size_t zero_coefficient_count;                       /**< q or 0. */
  double dispersion;                                   /**< NB2 alpha (0 for Poisson). */
  double* covariance;                                  /**< covariance_size^2 values, row-major. */
  size_t covariance_size;                              /**< 0 when inference failed. */
  datamunge_stats_ZeroAugmentedCountPrediction fitted; /**< Training predictions. */
  double log_likelihood;                               /**< Weighted log likelihood. */
  datamunge_stats_ZeroAugmentedCountStatus status;     /**< Diagnostic. */
} datamunge_stats_ZeroAugmentedCountResult;

/** @brief Releases predictions and zeroes them (NULL is accepted).  @param p The predictions. */
DATAMUNGE_C_API void datamunge_stats_ZeroAugmentedCountPrediction_clear(datamunge_stats_ZeroAugmentedCountPrediction* p);

/** @brief Releases a fit and zeroes it (NULL is accepted).  @param r The fit. */
DATAMUNGE_C_API void datamunge_stats_ZeroAugmentedCountResult_clear(datamunge_stats_ZeroAugmentedCountResult* r);

/** @brief Zero-inflated count regression.
 *  @param count_design n x p count design.  @param zero_design n x q logistic zero design.
 *  @param counts n counts.  @param ncounts n.  @param options Options.
 *  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("zero-augmented count: invalid inputs or no
 *          observed positive counts", "...: an active design column is zero", "...:
 *          rank-deficient design"); DATAMUNGE_LENGTH_ERROR ("zero-augmented count: parameter
 *          matrix exceeds capacity"); DATAMUNGE_OVERFLOW ("zero-augmented count: sum of weights
 *          exceeds working range", "...: no finite starting likelihood", "...: result exceeds
 *          finite double range", "...: predictor exceeds working range"); linear algebra errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_zero_inflated_count_regression(
    datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design, const size_t* counts, size_t ncounts,
    const datamunge_stats_ZeroAugmentedCountOptions* options, datamunge_stats_ZeroAugmentedCountResult* out);

/** @brief Hurdle count regression (arguments and errors as the zero-inflated fit). */
DATAMUNGE_C_API datamunge_status datamunge_stats_hurdle_count_regression(
    datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design, const size_t* counts, size_t ncounts,
    const datamunge_stats_ZeroAugmentedCountOptions* options, datamunge_stats_ZeroAugmentedCountResult* out);

/** @brief Predictions of a fitted model at new designs.
 *  @param model Zero mechanism (as an int; others are rejected).
 *  @param count_coefficients p coefficients.  @param p Their number.
 *  @param zero_coefficients q coefficients (q = 0 at the zero boundary).  @param q Their number.
 *  @param dispersion NB2 alpha (finite, >= 0).
 *  @param count_design n x p design.  @param zero_design n x q design (any columns when q = 0).
 *  @param offset Offsets, or NULL.  @param noffset 0 or n.
 *  @param out Receives the predictions (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("zero-augmented count: incompatible
 *          prediction inputs"); DATAMUNGE_OVERFLOW ("zero-augmented count: predictor exceeds
 *          working range", "zero-augmented count: result exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_zero_augmented_count_predict(
    int model, const double* count_coefficients, size_t p, const double* zero_coefficients, size_t q,
    double dispersion, datamunge_cmat_f64 count_design, datamunge_cmat_f64 zero_design, const double* offset,
    size_t noffset, datamunge_stats_ZeroAugmentedCountPrediction* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_H */
