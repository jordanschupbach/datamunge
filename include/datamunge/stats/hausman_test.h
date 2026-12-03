/** @file hausman_test.h
 *  @brief Hausman specification test on the shared coefficients of a fixed-effects and a
 *         random-effects fit, using the retained eigen-directions of the covariance difference.
 *
 *  Covariances are standardised by the larger shared variance of each term and handled in
 *  long double; directions with eigenvalues at most the cutoff are reported as untested.
 *
 *  C++: datamunge/stats/hausman_test.hpp wraps this API.
 *
 *  Reference: J. A. Hausman (1978), Specification tests in econometrics, Econometrica 46(6).
 */
#ifndef DATAMUNGE_STATS_HAUSMAN_TEST_H
#define DATAMUNGE_STATS_HAUSMAN_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One model's estimates (borrowed). */
typedef struct datamunge_stats_HausmanEstimates {
  const datamunge_text* terms;   /**< Unique, nonempty term labels. */
  size_t term_count;             /**< Number of labels. */
  const double* coefficients;    /**< Point estimates in term order. */
  size_t count;                  /**< Number of coefficients. */
  datamunge_cmat_f64 covariance; /**< count x count sampling covariance. */
} datamunge_stats_HausmanEstimates;

/** @brief Test result (arrays library-allocated; release with datamunge_stats_HausmanTestResult_free()). */
typedef struct datamunge_stats_HausmanTestResult {
  double statistic;              /**< Quadratic form on the retained directions. */
  size_t df;                     /**< Retained directions. */
  double p_value;                /**< Upper chi-square tail. */
  size_t* fixed_index;           /**< Index of each shared term in the fixed-effects model (count). */
  size_t count;                  /**< Number of shared terms. */
  double* difference;            /**< Fixed minus random estimates (count). */
  double* covariance_difference; /**< count x count row-major covariance difference. */
  double* untested_difference;   /**< Difference component in discarded directions (count). */
} datamunge_stats_HausmanTestResult;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_HausmanTestResult_free(datamunge_stats_HausmanTestResult* result);

/** @brief Runs the test on the terms the two models share (in fixed-effects order).
 *  @param fixed_effects Fixed-effects estimates.
 *  @param random_effects Random-effects estimates.
 *  @param relative_tolerance Rank cutoff relative to the covariance scale, in (0, 1).
 *  @param out Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid models, tolerance or no shared terms;
 *          DATAMUNGE_DOMAIN_ERROR for negative variances, indefinite covariances or a zero-rank
 *          difference; DATAMUNGE_OVERFLOW when a reported difference is not finite;
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hausman_test(const datamunge_stats_HausmanEstimates* fixed_effects,
                                                              const datamunge_stats_HausmanEstimates* random_effects,
                                                              double relative_tolerance,
                                                              datamunge_stats_HausmanTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HAUSMAN_TEST_H */
