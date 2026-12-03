/** @file union_merge_analysis.h
 *  @brief Seeded sorted overlapping integer runs for union-merge analyses.
 *
 *  C++: datamunge/algorithms/union_merge_analysis.hpp wraps this API
 *  (datamunge::algorithms::union_overlap_lists).
 */
#ifndef DATAMUNGE_ALGORITHMS_UNION_MERGE_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_UNION_MERGE_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fills @p rows sorted runs of @p length keys from the 31-bit LCG
 *         state = (1103515245 state + 12345) mod 2^31 (uint32 wraparound), key = state mod range.
 *  @param range Positive value range.
 *  @param rows Number of runs (at most 10000).
 *  @param length Keys per run (rows * length at most 1000000).
 *  @param seed Initial LCG state.
 *  @param[out] out Caller buffer of rows * length keys, row-major; each row ascending.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("overlap range"); DATAMUNGE_LENGTH_ERROR
 *          ("overlap budget"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_union_overlap_lists(int range, size_t rows, size_t length,
                                                                          uint32_t seed, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UNION_MERGE_ANALYSIS_H */
