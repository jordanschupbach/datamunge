/** @file levenshtein.h
 *  @brief Byte Levenshtein distance by a rolling row, with full-table capture and an optimal path.
 *
 *  Rows run over the longer string (b when lengths are equal), columns over the shorter one.
 *
 *  C++: datamunge/algorithms/levenshtein.hpp wraps this API (datamunge::algorithms::
 *  levenshtein_distance, levenshtein_analyze, levenshtein_trace).
 *
 *  Reference: V. I. Levenshtein (1966), Binary codes capable of correcting deletions, insertions,
 *  and reversals, Soviet Physics Doklady 10(8), 707-710.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEVENSHTEIN_H
#define DATAMUNGE_ALGORITHMS_LEVENSHTEIN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_algorithms_LevenshteinWork {
  size_t rows;            /**< Rows evaluated (longer length). */
  size_t cells;           /**< Cells evaluated (n m). */
  size_t equalities;      /**< Equal byte comparisons among cells. */
  size_t traceback_moves; /**< Path moves (trace only). */
} datamunge_algorithms_LevenshteinWork;

/** @brief Distance and work. */
typedef struct datamunge_algorithms_LevenshteinAnalysis {
  size_t distance;                           /**< Unit-cost edit distance. */
  datamunge_algorithms_LevenshteinWork work; /**< Counters. */
} datamunge_algorithms_LevenshteinAnalysis;

/** @brief One optimal-path move. */
typedef struct datamunge_algorithms_LevenshteinEdit {
  size_t row;         /**< Row before. */
  size_t column;      /**< Column before. */
  size_t next_row;    /**< Predecessor row. */
  size_t next_column; /**< Predecessor column. */
  size_t cost;        /**< Edge cost, 0 or 1. */
} datamunge_algorithms_LevenshteinEdit;

/** @brief Table and path. Release with datamunge_algorithms_LevenshteinTrace_free(). */
typedef struct datamunge_algorithms_LevenshteinTrace {
  bool rows_are_a;                                   /**< Whether a was strictly longer than b. */
  size_t* table;                                     /**< rows x cols DP table, row-major. */
  size_t rows;                                       /**< Longer length + 1. */
  size_t cols;                                       /**< Shorter length + 1. */
  datamunge_algorithms_LevenshteinEdit* path;        /**< Moves from the corner to the origin. */
  size_t path_length;                                /**< Number of moves. */
  datamunge_algorithms_LevenshteinAnalysis analysis; /**< Distance and work. */
  size_t captured_entries;                           /**< Bytes + table cells + moves. */
} datamunge_algorithms_LevenshteinTrace;

/** @brief Edit distance with work counts.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Levenshtein complete geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_analyze(datamunge_text a, datamunge_text b,
                                                                          datamunge_algorithms_LevenshteinAnalysis* out);

/** @brief Edit distance with the full table and an optimal path.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param max_entries Conservative record ceiling (cells + 2 (n + m)); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_levenshtein_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Levenshtein
 *          conservative capture quota", ...). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_trace(datamunge_text a, datamunge_text b,
                                                                        size_t max_entries,
                                                                        datamunge_algorithms_LevenshteinTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LevenshteinTrace_free(datamunge_algorithms_LevenshteinTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEVENSHTEIN_H */
