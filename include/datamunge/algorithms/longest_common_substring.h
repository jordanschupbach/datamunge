/** @file longest_common_substring.h
 *  @brief Longest common contiguous substring of two int sequences by a rolling-row
 *         common-suffix DP, with optional capture of every row and cell.
 *
 *  C++: datamunge/algorithms/longest_common_substring.hpp wraps this API
 *  (datamunge::algorithms::longest_common_substring, lcsubstring_analyze, lcsubstring_trace,
 *  lcsubstring_bytes). The first row-major strict maximum is selected.
 */
#ifndef DATAMUNGE_ALGORITHMS_LONGEST_COMMON_SUBSTRING_H
#define DATAMUNGE_ALGORITHMS_LONGEST_COMMON_SUBSTRING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief DP operation counts (C++: LCSubstringWork). */
typedef struct datamunge_algorithms_LCSubstringWork {
  size_t cells;   /**< Comparisons, n*m. */
  size_t matches; /**< Diagonal extensions. */
  size_t resets;  /**< Zero assignments. */
  size_t records; /**< Strict best-length improvements. */
} datamunge_algorithms_LCSubstringWork;

/** @brief Selected occurrence. Release with datamunge_algorithms_LCSubstringAnalysis_free(). */
typedef struct datamunge_algorithms_LCSubstringAnalysis {
  int* sequence;                             /**< Selected values (library-allocated, length entries). */
  size_t a_start;                            /**< Start in a (0 when empty). */
  size_t b_start;                            /**< Start in b (0 when empty). */
  size_t length;                             /**< Common length. */
  datamunge_algorithms_LCSubstringWork work; /**< Operation counts. */
} datamunge_algorithms_LCSubstringAnalysis;

/** @brief One DP cell write (C++: LCSubstringCell). */
typedef struct datamunge_algorithms_LCSubstringCell {
  size_t i;        /**< One-based row. */
  size_t j;        /**< One-based column. */
  bool equal;      /**< a[i-1] == b[j-1]. */
  size_t diagonal; /**< Diagonal value read on equality, else 0. */
  size_t value;    /**< Written common-suffix length. */
  bool new_best;   /**< Strict improvement. */
} datamunge_algorithms_LCSubstringCell;

/** @brief Complete record. Release with datamunge_algorithms_LCSubstringTrace_free(). */
typedef struct datamunge_algorithms_LCSubstringTrace {
  int* a;                                      /**< Copy of a. */
  size_t a_count;                              /**< Length of a. */
  int* b;                                      /**< Copy of b. */
  size_t b_count;                              /**< Length of b. */
  size_t* rows;                                /**< row_count rows of row_size values, row-major. */
  size_t row_count;                            /**< a_count + 1. */
  size_t row_size;                             /**< b_count + 1. */
  datamunge_algorithms_LCSubstringCell* cells; /**< Chronological cell writes. */
  size_t cell_count;                           /**< a_count * b_count. */
  datamunge_algorithms_LCSubstringAnalysis analysis; /**< Result. */
  size_t captured_entries;                     /**< Logical capture count. */
} datamunge_algorithms_LCSubstringTrace;

/** @brief Analyzes the longest common substring.
 *  @param a First sequence.
 *  @param n Length of a.
 *  @param b Second sequence.
 *  @param m Length of b.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("LCSubstring: count overflow", "LCSubstring:
 *          sequence geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lcsubstring_analyze(
    const int* a, size_t n, const int* b, size_t m, datamunge_algorithms_LCSubstringAnalysis* out);

/** @brief The same run with complete capture.
 *  @param a First sequence.
 *  @param n Length of a.
 *  @param b Second sequence.
 *  @param m Length of b.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR (also "LCSubstring: complete trace quota");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lcsubstring_trace(const int* a, size_t n, const int* b,
                                                                        size_t m, size_t max_entries,
                                                                        datamunge_algorithms_LCSubstringTrace* out);

/** @brief Widens bytes to unsigned values 0..255.
 *  @param text Bytes.
 *  @param n Number of bytes.
 *  @param out Caller buffer of @p n ints. */
DATAMUNGE_C_API void datamunge_algorithms_lcsubstring_bytes(const char* text, size_t n, int* out);

/** @brief Releases an analysis' members and zeroes it (NULL ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LCSubstringAnalysis_free(datamunge_algorithms_LCSubstringAnalysis* analysis);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LCSubstringTrace_free(datamunge_algorithms_LCSubstringTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LONGEST_COMMON_SUBSTRING_H */
