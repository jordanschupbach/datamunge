/** @file chudnovsky.h
 *  @brief Chudnovsky series for pi in double precision via the term-ratio recurrence, with an
 *         optional per-term record and a truncation-error bound.
 *
 *  C++: datamunge/algorithms/chudnovsky.hpp wraps this API (datamunge::algorithms::chudnovsky_pi,
 *  chudnovsky_pi_trace, chudnovsky_term_ratio, chudnovsky_digits_per_term,
 *  chudnovsky_log10_truncation_bound).
 *
 *  Reference: D. V. Chudnovsky and G. V. Chudnovsky (1988), Approximations and complex multiplication
 *  according to Ramanujan, in Ramanujan Revisited, Academic Press, pp. 375-472.
 */
#ifndef DATAMUNGE_ALGORITHMS_CHUDNOVSKY_H
#define DATAMUNGE_ALGORITHMS_CHUDNOVSKY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Why the series stopped. */
typedef enum datamunge_algorithms_ChudnovskyStop {
  DATAMUNGE_ALGORITHMS_CHUDNOVSKY_UNPROCESSED = 0,     /**< Nothing evaluated. */
  DATAMUNGE_ALGORITHMS_CHUDNOVSKY_REQUESTED_TERMS = 1, /**< All requested terms were added. */
  DATAMUNGE_ALGORITHMS_CHUDNOVSKY_TERM_UNDERFLOW = 2   /**< A term became zero (its addition is included). */
} datamunge_algorithms_ChudnovskyStop;

/** @brief One term. */
typedef struct datamunge_algorithms_ChudnovskyStep {
  int index;                /**< Series index. */
  double ratio_to_previous; /**< a_k / a_(k-1) (0 for index 0). */
  double term;              /**< Term. */
  double sum_before;        /**< Sum before adding. */
  double sum_after;         /**< Sum after adding. */
  double estimate;          /**< Estimate of pi after adding. */
  bool sum_changed;         /**< Whether the addition changed the sum. */
} datamunge_algorithms_ChudnovskyStep;

/** @brief Estimate with per-term records. Release with datamunge_algorithms_ChudnovskyTrace_free(). */
typedef struct datamunge_algorithms_ChudnovskyTrace {
  double value;              /**< Final estimate. */
  int terms_requested;       /**< Requested terms. */
  int terms_evaluated;       /**< Terms added. */
  int first_unchanged_index; /**< First addition that did not change the sum, or -1. */
  int ratio_evaluations;     /**< Ratio evaluations. */
  int sum_additions;         /**< Additions. */
  datamunge_algorithms_ChudnovskyStop stop; /**< Stop reason. */
  datamunge_algorithms_ChudnovskyStep* steps; /**< One record per added term. */
  size_t step_count;         /**< Number of records. */
} datamunge_algorithms_ChudnovskyTrace;

/** @brief Ratio a_(index+1) / a_index of consecutive series terms.
 *  @param index Nonnegative index.
 *  @param out Receives the ratio.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("chudnovsky: ratio index must be nonnegative"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chudnovsky_term_ratio(int index, double* out);

/** @brief Asymptotic decimal digits gained per term, -log10(72 / 640320^3 * 24).
 *  @return Digits per term (about 14.18). */
DATAMUNGE_C_API double datamunge_algorithms_chudnovsky_digits_per_term(void);

/** @brief log10 of an upper bound on the truncation error after @p terms terms.
 *  @param terms Positive term count.
 *  @param out Receives the bound.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("chudnovsky: truncation term count must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chudnovsky_log10_truncation_bound(int terms, double* out);

/** @brief Pi from the first @p terms series terms (stopping early if a term underflows).
 *  @param terms Positive term count.
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("chudnovsky_pi: terms must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chudnovsky_pi(int terms, double* out);

/** @brief As datamunge_algorithms_chudnovsky_pi(), recording every term.
 *  @param terms Positive term count.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_chudnovsky_pi(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chudnovsky_pi_trace(int terms, datamunge_algorithms_ChudnovskyTrace* out);

/** @brief Releases the records of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ChudnovskyTrace_free(datamunge_algorithms_ChudnovskyTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHUDNOVSKY_H */
