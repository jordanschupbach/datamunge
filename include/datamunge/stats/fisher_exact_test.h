/** @file fisher_exact_test.h
 *  @brief Fisher's exact test of a 2x2 table with conditional hypergeometric tails.
 *
 *  C++: datamunge/stats/fisher_exact_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_FISHER_EXACT_TEST_H
#define DATAMUNGE_STATS_FISHER_EXACT_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fisher's exact test of the table [[a, b], [c, d]] (statistic a, estimate1 = ad/bc).
 *  @param a Row 1, column 1 count.  @param b Row 1, column 2.  @param c Row 2, column 1.  @param d Row 2, column 2.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("fisher_exact_test_2x2: count total overflow", the
 *          shared alternative check) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fisher_exact_test_2x2(size_t a, size_t b, size_t c, size_t d,
                                                                       datamunge_stats_Alternative alternative,
                                                                       datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FISHER_EXACT_TEST_H */
