/** @file mvn_probability.h
 *  @brief Multivariate normal and Student t rectangle probabilities by Genz's separation of
 *         variables with variable reordering and randomized Korobov (Richtmyer) lattice rules.
 *
 *  C++: datamunge/stats/mvn_probability.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MVN_PROBABILITY_H
#define DATAMUNGE_STATS_MVN_PROBABILITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Integration controls (C++ defaults: 1e-4, 100000 points, 12 shifts, seed 1). */
typedef struct datamunge_stats_MvnProbabilityOptions {
  double abs_tol;    /**< Stop once the error estimate is at most this. */
  size_t max_points; /**< Upper limit on integrand evaluations. */
  size_t shifts;     /**< Random shifts of each lattice rule (at least 2). */
  uint64_t seed;     /**< Seed of the MT19937-64 engine drawing the shifts (datamunge_random_uniform01). */
} datamunge_stats_MvnProbabilityOptions;

/** @brief Probability estimate. */
typedef struct datamunge_stats_MvnProbability {
  double value;  /**< Estimate of P(a <= X <= b), clipped to [0, 1]. */
  double error;  /**< Three standard errors of the weighted estimate. */
  size_t points; /**< Integrand evaluations (antithetic pairs count twice). */
  int converged; /**< Nonzero when error reached abs_tol within max_points. */
} datamunge_stats_MvnProbability;

/** @brief P(lower <= X <= upper) for X ~ N(mean, covariance) of dimension d = @p nl.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multivariate rectangle probability: bounds,
 *          mean and covariance must have matching nonzero size", "...: need abs_tol > 0, at least
 *          two shifts and max_points > 0", "...: need lower <= upper with -inf/+inf only on the open
 *          side", "...: mean must be finite", "...: covariance must be finite and symmetric",
 *          "mvn_rectangle_probability: covariance must be positive definite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mvn_rectangle_probability(
    const double* lower, size_t nl, const double* upper, size_t nu, const double* mean, size_t nm,
    datamunge_cmat_f64 covariance, const datamunge_stats_MvnProbabilityOptions* options,
    datamunge_stats_MvnProbability* out);

/** @brief P(X <= upper) for X ~ N(mean, covariance).
 *  @return As datamunge_stats_mvn_rectangle_probability(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_mvn_cdf(const double* upper, size_t nu, const double* mean,
                                                        size_t nm, datamunge_cmat_f64 covariance,
                                                        const datamunge_stats_MvnProbabilityOptions* options,
                                                        datamunge_stats_MvnProbability* out);

/** @brief P(lower <= X <= upper) for a multivariate t with @p df degrees of freedom, location and
 *         scale matrix.
 *  @return As datamunge_stats_mvn_rectangle_probability(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("mvt_rectangle_probability: degrees of freedom must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_mvt_rectangle_probability(
    const double* lower, size_t nl, const double* upper, size_t nu, const double* location, size_t nm,
    datamunge_cmat_f64 scale, double df, const datamunge_stats_MvnProbabilityOptions* options,
    datamunge_stats_MvnProbability* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MVN_PROBABILITY_H */
