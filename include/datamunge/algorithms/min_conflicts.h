/** @file min_conflicts.h
 *  @brief Min-conflicts local search for n-queens: greedy randomized initial placement, then
 *         repairs of a random conflicted row to a random minimum-cost column, seeded with
 *         MT19937-64, with optional capture of every move.
 *
 *  C++: datamunge/algorithms/min_conflicts.hpp wraps this API
 *  (datamunge::algorithms::min_conflicts_nqueens, min_conflicts_nqueens_trace). Ties are broken
 *  by word % count on raw MT19937-64 words.
 */
#ifndef DATAMUNGE_ALGORITHMS_MIN_CONFLICTS_H
#define DATAMUNGE_ALGORITHMS_MIN_CONFLICTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Final board. Release with datamunge_algorithms_NQueensResult_free(). */
typedef struct datamunge_algorithms_NQueensResult {
  int* queens;        /**< Column of each row (library-allocated; NULL for n = 0). */
  size_t queen_count; /**< n. */
  bool solved;        /**< No attacking pairs remain. */
  int steps;          /**< Repair moves made. */
} datamunge_algorithms_NQueensResult;

/** @brief One placement or repair (C++: NQueensMove). Arrays are library-allocated. */
typedef struct datamunge_algorithms_NQueensMove {
  bool initialization;        /**< Initial placement. */
  int row;                    /**< Row. */
  int column_before;          /**< Previous column, -1 on initialization. */
  int column_after;           /**< Chosen column. */
  int* conflicted;            /**< Conflicted rows before a repair. */
  size_t conflicted_count;    /**< Number of conflicted rows. */
  int* costs;                 /**< Cost of every column. */
  size_t cost_count;          /**< n. */
  int* candidates;            /**< Minimum-cost columns. */
  size_t candidate_count;     /**< Number of candidates. */
  uint64_t row_draw;          /**< Row word (0 on initialization). */
  uint64_t column_draw;       /**< Column word. */
  long long conflicts_before; /**< Attacking pairs before. */
  long long conflicts_after;  /**< Attacking pairs after. */
} datamunge_algorithms_NQueensMove;

/** @brief Complete record. Release with datamunge_algorithms_NQueensTrace_free(). */
typedef struct datamunge_algorithms_NQueensTrace {
  int n;                                     /**< Board size. */
  int max_steps;                             /**< Repair cap. */
  unsigned long long seed;                   /**< Seed. */
  datamunge_algorithms_NQueensResult result; /**< Result. */
  datamunge_algorithms_NQueensMove* moves;   /**< Initial placements then repairs. */
  size_t move_count;                         /**< Number of moves. */
  size_t captured_entries;                   /**< Logical capture count. */
} datamunge_algorithms_NQueensTrace;

/** @brief Solves n-queens by min-conflicts.
 *  @param n Board size (>= 0).
 *  @param max_steps Repair cap (>= 0).
 *  @param seed MT19937-64 seed.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("min_conflicts: negative size or step cap");
 *          DATAMUNGE_LENGTH_ERROR ("min_conflicts: count geometry exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_min_conflicts_nqueens(int n, int max_steps,
                                                                            unsigned long long seed,
                                                                            datamunge_algorithms_NQueensResult* out);

/** @brief Solves with capture.
 *  @param n Board size.
 *  @param max_steps Repair cap.
 *  @param seed Seed.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As nqueens(); DATAMUNGE_LENGTH_ERROR ("min_conflicts: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_min_conflicts_nqueens_trace(
    int n, int max_steps, unsigned long long seed, size_t max_entries, datamunge_algorithms_NQueensTrace* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The result. */
DATAMUNGE_C_API void datamunge_algorithms_NQueensResult_free(datamunge_algorithms_NQueensResult* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NQueensTrace_free(datamunge_algorithms_NQueensTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MIN_CONFLICTS_H */
