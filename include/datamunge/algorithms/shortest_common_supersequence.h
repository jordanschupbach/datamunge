/** @file shortest_common_supersequence.h
 *  @brief Shortest common supersequence of two int sequences via an LCS table, with work and history.
 *
 *  C++: datamunge/algorithms/shortest_common_supersequence.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHORTEST_COMMON_SUPERSEQUENCE_H
#define DATAMUNGE_ALGORITHMS_SHORTEST_COMMON_SUPERSEQUENCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Size and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SCSOptions {
  size_t max_length;        /**< Length of either sequence (default 10000). */
  size_t max_cells;         /**< (n+1)*(m+1) LCS cells (default 1000000). */
  size_t max_trace_entries; /**< Captured input scalars, table cells and backtrack records (default 1000000). */
} datamunge_algorithms_SCSOptions;

/** @brief Backtrack branch (same values as C++ SCSChoice). */
typedef enum datamunge_algorithms_SCSChoice {
  DATAMUNGE_ALGORITHMS_SCS_SHARED = 0, /**< Equal values consume both sequences. */
  DATAMUNGE_ALGORITHMS_SCS_FIRST = 1,  /**< Emit from the first sequence (wins DP ties). */
  DATAMUNGE_ALGORITHMS_SCS_SECOND = 2  /**< Emit from the second sequence. */
} datamunge_algorithms_SCSChoice;

/** @brief One reverse-emission step. */
typedef struct datamunge_algorithms_SCSStep {
  size_t first_size;                     /**< Remaining first prefix length before the step. */
  size_t second_size;                    /**< Remaining second prefix length before the step. */
  datamunge_algorithms_SCSChoice choice; /**< Branch taken. */
  int value;                             /**< Emitted value. */
} datamunge_algorithms_SCSStep;

/** @brief Result and work. Release with datamunge_algorithms_SCSRun_free(). */
typedef struct datamunge_algorithms_SCSRun {
  int* sequence;                       /**< Forward-order supersequence. */
  size_t sequence_size;                /**< Its length, n + m - lcs_length. */
  size_t lcs_length;                   /**< LCS length. */
  size_t equality_tests;               /**< Value equality checks. */
  size_t score_comparisons;            /**< Upper/left cell comparisons. */
  int* table;                          /**< (n+1) x (m+1) row-major LCS table (trace only), else NULL. */
  size_t table_rows;                   /**< n + 1 when captured. */
  size_t table_cols;                   /**< m + 1 when captured. */
  datamunge_algorithms_SCSStep* steps; /**< Reverse-emission steps (trace only), else NULL. */
  size_t steps_size;                   /**< Number of steps. */
} datamunge_algorithms_SCSRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SCSOptions datamunge_algorithms_SCSOptions_default(void) {
  datamunge_algorithms_SCSOptions o;
  o.max_length = 10000;
  o.max_cells = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Computes one shortest common supersequence (first sequence wins DP ties).
 *  @param first First sequence.
 *  @param n Its length.
 *  @param second Second sequence.
 *  @param m Its length.
 *  @param options Policies.
 *  @param capture Nonzero to keep the table and steps.
 *  @param out Receives the run; release with datamunge_algorithms_SCSRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("SCS: input/table capacity", "SCS: intrinsic table
 *          policy", "SCS: capture capacity", "SCS: history policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shortest_common_supersequence_run(
    const int* first, size_t n, const int* second, size_t m, datamunge_algorithms_SCSOptions options, int capture,
    datamunge_algorithms_SCSRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SCSRun_free(datamunge_algorithms_SCSRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHORTEST_COMMON_SUPERSEQUENCE_H */
