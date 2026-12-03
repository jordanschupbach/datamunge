/** @file lcs.h
 *  @brief Longest common subsequence of integer sequences by the full prefix-length table.
 *
 *  Traceback prefers Up on unequal-value ties, so the result is deterministic.
 *
 *  C++: datamunge/algorithms/lcs.hpp wraps this API (datamunge::algorithms::
 *  longest_common_subsequence, lcs_analyze, lcs_trace).
 *
 *  Reference: R. A. Wagner and M. J. Fischer (1974), The string-to-string correction problem,
 *  J. ACM 21(1), 168-173.
 */
#ifndef DATAMUNGE_ALGORITHMS_LCS_H
#define DATAMUNGE_ALGORITHMS_LCS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_algorithms_LCSWork {
  size_t cells;           /**< Nonboundary DP cells (n m). */
  size_t traceback_steps; /**< Traceback moves. */
  size_t matches;         /**< Diagonal matches (output length). */
} datamunge_algorithms_LCSWork;

/** @brief Traceback direction. */
typedef enum datamunge_algorithms_LCSMove {
  DATAMUNGE_ALGORITHMS_LCS_MATCH = 0, /**< Diagonal match. */
  DATAMUNGE_ALGORITHMS_LCS_UP = 1,    /**< Drop the last element of a. */
  DATAMUNGE_ALGORITHMS_LCS_LEFT = 2   /**< Drop the last element of b. */
} datamunge_algorithms_LCSMove;

/** @brief One traceback move. */
typedef struct datamunge_algorithms_LCSStep {
  size_t i;                          /**< a prefix length before the move. */
  size_t j;                          /**< b prefix length before the move. */
  datamunge_algorithms_LCSMove move; /**< Direction. */
} datamunge_algorithms_LCSStep;

/** @brief Subsequence and work. Release with datamunge_algorithms_LCSAnalysis_free(). */
typedef struct datamunge_algorithms_LCSAnalysis {
  int* sequence;                     /**< Subsequence in forward order. */
  size_t length;                     /**< Its length. */
  datamunge_algorithms_LCSWork work; /**< Counters. */
} datamunge_algorithms_LCSAnalysis;

/** @brief Table and moves. Release with datamunge_algorithms_LCSTrace_free(). */
typedef struct datamunge_algorithms_LCSTrace {
  int* table;                              /**< (n + 1) x (m + 1) prefix lengths, row-major. */
  size_t rows;                             /**< n + 1. */
  size_t cols;                             /**< m + 1. */
  datamunge_algorithms_LCSStep* steps;     /**< Moves from the corner toward the boundary. */
  size_t step_count;                       /**< Number of moves. */
  datamunge_algorithms_LCSAnalysis analysis; /**< Result and work. */
  size_t captured_entries;                 /**< n + m + table cells + moves. */
} datamunge_algorithms_LCSTrace;

/** @brief Longest common subsequence with work counts.
 *  @param a First sequence.
 *  @param n Its length.
 *  @param b Second sequence.
 *  @param m Its length.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("LCS complete geometry", "LCS table geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lcs_analyze(const int* a, size_t n, const int* b, size_t m,
                                                                  datamunge_algorithms_LCSAnalysis* out);

/** @brief LCS with the table and traceback recorded.
 *  @param a First sequence.
 *  @param n Its length.
 *  @param b Second sequence.
 *  @param m Its length.
 *  @param max_entries Conservative record ceiling ((n+1)(m+1) + 2(n+m)); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lcs_analyze(), plus DATAMUNGE_LENGTH_ERROR ("LCS complete conservative
 *          capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lcs_trace(const int* a, size_t n, const int* b, size_t m,
                                                                size_t max_entries, datamunge_algorithms_LCSTrace* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LCSAnalysis_free(datamunge_algorithms_LCSAnalysis* analysis);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LCSTrace_free(datamunge_algorithms_LCSTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LCS_H */
