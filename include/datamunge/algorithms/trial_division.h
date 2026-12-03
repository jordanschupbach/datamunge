/** @file trial_division.h
 *  @brief Trial-division factorization with remainder-test accounting.
 *
 *  C++: datamunge/algorithms/trial_division.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRIAL_DIVISION_H
#define DATAMUNGE_ALGORITHMS_TRIAL_DIVISION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Upper bound on the number of prime factors of a 64-bit integer. */
#define DATAMUNGE_ALGORITHMS_TRIAL_DIVISION_MAX_FACTORS 64

/** @brief Factors and work counters. */
typedef struct datamunge_algorithms_TrialDivisionWork {
  uint64_t factors[DATAMUNGE_ALGORITHMS_TRIAL_DIVISION_MAX_FACTORS]; /**< Prime factors, nondecreasing, with multiplicity. */
  size_t factor_count;   /**< Number of factors (0 for n = 1). */
  size_t tests;          /**< Remainder tests, including unsuccessful ones. */
  size_t odd_candidates; /**< Distinct odd candidates visited. */
} datamunge_algorithms_TrialDivisionWork;

/** @brief Factors @p n by dividing out 2 and then odd candidates up to sqrt of the cofactor.
 *  @param n Positive integer.  @param max_tests Remainder-test cap (a cap of 0 fails on the first test).
 *  @param out Receives the work.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("trial division: zero");
 *          DATAMUNGE_LENGTH_ERROR ("trial division: work limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trial_division_work(uint64_t n, size_t max_tests,
                                                                          datamunge_algorithms_TrialDivisionWork* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRIAL_DIVISION_H */
