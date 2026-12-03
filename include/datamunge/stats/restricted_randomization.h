/** @file restricted_randomization.h
 *  @brief Blocked (restricted) randomization tests and test-inversion intervals for a treatment effect.
 *
 *  C++: datamunge/stats/restricted_randomization.hpp (RestrictedRandomization) wraps this API.
 */
#ifndef DATAMUNGE_STATS_RESTRICTED_RANDOMIZATION_H
#define DATAMUNGE_STATS_RESTRICTED_RANDOMIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A built randomization reference: sorted extreme-effect interval endpoints. */
typedef struct datamunge_stats_RestrictedRandomization {
  long double estimate; /**< Size-weighted observed contrast before rounding. */
  int simulated;        /**< Whether the reference is Monte Carlo (plus-one correction). */
  double* starts;       /**< Sorted inclusive lower endpoints (count values, datamunge_alloc). */
  double* ends;         /**< Sorted inclusive upper endpoints (count values, datamunge_alloc). */
  size_t count;         /**< Number of reference assignments. */
} datamunge_stats_RestrictedRandomization;

/** @brief Builds the reference by exact enumeration (@p source NULL; at most @p limit assignments) or from
 *         @p limit Monte Carlo draws of independent within-block permutations (@p source non-NULL).
 *  @param outcomes Finite outcomes.  @param n Their count.  @param treated n arm indicators.
 *  @param n_treated Their count.  @param blocks n block labels.  @param n_blocks Their count.
 *  @param limit Assignment limit or draw count (positive).  @param source Random source, or NULL for exact.
 *  @param out Receives the reference (left empty on failure; release with _clear).
 *  @return DATAMUNGE_OK, the shared sample check, DATAMUNGE_INVALID_ARGUMENT ("restricted randomization: invalid
 *          input dimensions or assignment count", "restricted randomization: each block must contain both arms"),
 *          DATAMUNGE_OVERFLOW ("restricted randomization: observed effect out of range"), DATAMUNGE_LENGTH_ERROR
 *          ("restricted randomization: exact assignment limit exceeded"), a source error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_restricted_randomization(
    const double* outcomes, size_t n, const bool* treated, size_t n_treated, const size_t* blocks, size_t n_blocks,
    size_t limit, datamunge_random_Source* source, datamunge_stats_RestrictedRandomization* out);

/** @brief Releases the endpoints and zeroes @p r (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_RestrictedRandomization_clear(datamunge_stats_RestrictedRandomization* r);

/** @brief Two-sided test of a constant additive effect @p null_effect.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("restricted randomization: null effect must be finite") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_RestrictedRandomization_test(
    const datamunge_stats_RestrictedRandomization* r, double null_effect, datamunge_stats_HypothesisTestResult* out);

/** @brief Test-inversion confidence interval (possibly infinite).
 *  @return DATAMUNGE_OK or the shared confidence check. */
DATAMUNGE_C_API datamunge_status datamunge_stats_RestrictedRandomization_confidence_interval(
    const datamunge_stats_RestrictedRandomization* r, double confidence_level, double* lower, double* upper);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RESTRICTED_RANDOMIZATION_H */
