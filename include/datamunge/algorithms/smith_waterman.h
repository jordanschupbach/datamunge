/** @file smith_waterman.h
 *  @brief Smith-Waterman local alignment with optional DP table and traceback capture.
 *
 *  The recurrence H(i,j) = max(0, diagonal, up, left) is evaluated in 64-bit and must fit int.
 *  The first strict maximum in row-major order ends the local alignment; the traceback prefers
 *  diagonal, then up, then left, and stops at a zero cell or a border.
 *
 *  C++: datamunge/algorithms/smith_waterman.hpp wraps this API.
 *
 *  Reference: T. F. Smith and M. S. Waterman (1981), Identification of common molecular
 *  subsequences, Journal of Molecular Biology 147(1), 195-197.
 */
#ifndef DATAMUNGE_ALGORITHMS_SMITH_WATERMAN_H
#define DATAMUNGE_ALGORITHMS_SMITH_WATERMAN_H

#include <datamunge/algorithms/alignment_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables each); the C++ defaults are 1e6 and 1e6. */
typedef struct datamunge_algorithms_SmithWatermanOptions {
  size_t max_cells;       /**< Cap on the bordered table size (n+1)(m+1). */
  size_t max_trace_steps; /**< Cap on captured traceback records. */
} datamunge_algorithms_SmithWatermanOptions;

/** @brief One traceback state. */
typedef struct datamunge_algorithms_SmithWatermanStep {
  size_t row;    /**< First-prefix length before the move. */
  size_t column; /**< Second-prefix length before the move. */
  int score;     /**< DP value at this state. */
  char move;     /**< 'D' diagonal, 'U' first byte against a gap, 'L' gap against second byte. */
} datamunge_algorithms_SmithWatermanStep;

/** @brief Library-owned local alignment, coordinates, counters and optional captures. Release
 *         with datamunge_algorithms_SmithWatermanRun_free(). */
typedef struct datamunge_algorithms_SmithWatermanRun {
  datamunge_algorithms_Alignment alignment;         /**< Local score and gapped rows. */
  size_t begin_a;                                   /**< First-input substring start. */
  size_t end_a;                                     /**< First-input substring end (exclusive). */
  size_t begin_b;                                   /**< Second-input substring start. */
  size_t end_b;                                     /**< Second-input substring end (exclusive). */
  size_t evaluated_cells;                           /**< Interior recurrence evaluations. */
  size_t traceback_steps;                           /**< Backtracking moves. */
  int* table;                                       /**< Captured (n+1)x(m+1) row-major table or NULL. */
  size_t table_rows;                                /**< n + 1 when captured, else 0. */
  size_t table_columns;                             /**< m + 1 when captured, else 0. */
  datamunge_algorithms_SmithWatermanStep* traceback; /**< Captured moves or NULL. */
  size_t traceback_count;                           /**< Number of captured moves. */
} datamunge_algorithms_SmithWatermanRun;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_SmithWatermanRun_free(datamunge_algorithms_SmithWatermanRun* r);

/** @brief Best local alignment.
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer scores; the gap must be nonpositive.
 *  @param options Caps.
 *  @param out Receives the run (no table/traceback).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("smith waterman: nonpositive gap");
 *          DATAMUNGE_LENGTH_ERROR ("smith waterman: cells capacity", "smith waterman: DP
 *          policy"); DATAMUNGE_OVERFLOW ("smith waterman: score capacity");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_smith_waterman_run(
    const char* a, size_t a_size, const char* b, size_t b_size, datamunge_algorithms_AlignmentScoring scoring,
    datamunge_algorithms_SmithWatermanOptions options, datamunge_algorithms_SmithWatermanRun* out);

/** @brief The run, also capturing the table and the traceback.
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer scores.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_smith_waterman_run(), plus DATAMUNGE_LENGTH_ERROR ("smith
 *          waterman: trace policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_smith_waterman_trace(
    const char* a, size_t a_size, const char* b, size_t b_size, datamunge_algorithms_AlignmentScoring scoring,
    datamunge_algorithms_SmithWatermanOptions options, datamunge_algorithms_SmithWatermanRun* out);

/** @brief Best local alignment under the default caps (1e6 cells, 1e6 steps).
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer scores.
 *  @param out Receives the alignment.
 *  @return As datamunge_algorithms_smith_waterman_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_smith_waterman(const char* a, size_t a_size, const char* b,
                                                                     size_t b_size,
                                                                     datamunge_algorithms_AlignmentScoring scoring,
                                                                     datamunge_algorithms_Alignment* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SMITH_WATERMAN_H */
