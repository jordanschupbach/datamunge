/** @file sample_moments.h
 *  @brief Weighted moments, shape and L-moments, Lorenz curves, Fieller sets and delta-method covariances.
 *
 *  C++: datamunge/stats/sample_moments.hpp wraps this API. Widened results outside the double range fail with
 *  DATAMUNGE_INVALID_ARGUMENT ("sample moments: moment overflow").
 */
#ifndef DATAMUNGE_STATS_SAMPLE_MOMENTS_H
#define DATAMUNGE_STATS_SAMPLE_MOMENTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Weight interpretation (C++ SampleWeightType). */
typedef enum datamunge_stats_SampleWeightType {
  DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_ANALYTIC = 0, /**< Relative weights, divisor W - sum(w^2)/W. */
  DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_FREQUENCY = 1 /**< Integer counts, divisor W - 1. */
} datamunge_stats_SampleWeightType;

/** @brief Weighted column means and covariance of an n x p matrix.
 *  @param mean p results.  @param covariance p x p row-major results.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("weighted_sample_moments: weights must match a nonempty
 *          matrix", "...: unknown weight type", "...: invalid weight", "...: need positive weight",
 *          "...: observations must be finite", "...: nonpositive covariance divisor", the overflow error) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_weighted_sample_moments(datamunge_cmat_f64 values,
                                                                         const double* weights, size_t n_weights,
                                                                         datamunge_stats_SampleWeightType type,
                                                                         double* mean, double* covariance);

/** @brief Moment skewness and excess kurtosis (C++ SampleShape). */
typedef struct datamunge_stats_SampleShape {
  double skewness;        /**< Standardized third central moment. */
  double excess_kurtosis; /**< Standardized fourth central moment less three. */
} datamunge_stats_SampleShape;

/** @brief Sample skewness and excess kurtosis, optionally bias corrected.
 *  @return DATAMUNGE_OK, the sample check (4 values when corrected, else 2) or DATAMUNGE_INVALID_ARGUMENT
 *          ("sample_shape: positive variance required"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_sample_shape(const double* values, size_t n, int bias_correct,
                                                              datamunge_stats_SampleShape* out);

/** @brief First four sample L-moments (C++ SampleLMoments; has_ratios replaces the optionals). */
typedef struct datamunge_stats_SampleLMoments {
  double location; /**< Sample mean. */
  double scale;    /**< Second L-moment. */
  double third;    /**< Third L-moment. */
  double fourth;   /**< Fourth L-moment. */
  double skewness; /**< third / scale when has_ratios. */
  double kurtosis; /**< fourth / scale when has_ratios. */
  int has_ratios;  /**< Zero for constant data. */
} datamunge_stats_SampleLMoments;

/** @brief Unbiased sample L-moments from probability-weighted moments.
 *  @return DATAMUNGE_OK, the sample check (4 values), the overflow error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_sample_l_moments(const double* values, size_t n,
                                                                  datamunge_stats_SampleLMoments* out);

/** @brief Weighted Lorenz curve and Gini coefficient.
 *  @param weights NULL (with n_weights 0) for unit weights.
 *  @param population_share,value_share n + 1 slots each; *count receives the used length (positive weights + 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("lorenz_curve: weights must match observations",
 *          "...: expected nonnegative observations and weights", "...: positive total weighted value required",
 *          "...: weighted value underflow") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lorenz_curve(const double* values, size_t n, const double* weights,
                                                              size_t n_weights, double* population_share,
                                                              double* value_share, size_t* count, double* gini);

/** @brief Fieller confidence set for numerator / denominator: up to two intervals (possibly unbounded).
 *  @param lower,upper Two slots each.  @param count Receives 0, 1 or 2.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("fieller_confidence_set: invalid estimates or
 *          uncertainty", "fieller_confidence_set: covariance matrix must be positive semidefinite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_fieller_confidence_set(double numerator, double denominator,
                                                                        double numerator_variance,
                                                                        double denominator_variance,
                                                                        double covariance, double critical_value,
                                                                        double* lower, double* upper, size_t* count);

/** @brief J S J' for a q x p Jacobian and the symmetrized p x p covariance S.
 *  @param out q x q row-major results.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("delta_method_covariance: incompatible or empty matrix
 *          dimensions", "...: Jacobian entries must be finite", "...: covariance must be finite and symmetric
 *          with nonnegative diagonal", the overflow error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_delta_method_covariance(datamunge_cmat_f64 jacobian,
                                                                         datamunge_cmat_f64 covariance, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SAMPLE_MOMENTS_H */
