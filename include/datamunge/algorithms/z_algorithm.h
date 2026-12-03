/** @file z_algorithm.h
 *  @brief Instrumented Z-array preprocessing and Z-algorithm exact search over bytes.
 *
 *  C++: datamunge/algorithms/z_algorithm.hpp wraps this API (DataFrame assembly stays C++).
 *
 *  Reference: Gusfield (1997), Algorithms on Strings, Trees, and Sequences, section 1.4.
 */
#ifndef DATAMUNGE_ALGORITHMS_Z_ALGORITHM_H
#define DATAMUNGE_ALGORITHMS_Z_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of columns of datamunge_algorithms_z_array_trace(). */
#define DATAMUNGE_ALGORITHMS_Z_TRACE_COLUMNS 9
/** @brief Number of numeric columns of datamunge_algorithms_z_search_summary(). */
#define DATAMUNGE_ALGORITHMS_Z_SUMMARY_COLUMNS 8

/** @brief Z-array with comparison counters. */
typedef struct datamunge_algorithms_ZArrayStats {
  size_t* values;                /**< Z[i] (library-allocated, `size` entries; NULL when empty). */
  size_t size;                   /**< Number of entries (the input length). */
  size_t comparisons;            /**< Actual symbol equality tests. */
  size_t successful_comparisons; /**< Equality tests that extend a match. */
  size_t box_reuses;             /**< Positions initialised from the current rightmost Z-box. */
} datamunge_algorithms_ZArrayStats;

/** @brief Z-algorithm search result with counters. */
typedef struct datamunge_algorithms_ZSearchStats {
  size_t* positions;        /**< Sorted match offsets, overlaps included (library-allocated). */
  size_t count;             /**< Number of positions. */
  size_t comparisons;       /**< Symbol equality tests during preprocessing. */
  size_t processed_symbols; /**< Virtual sequence length, or zero for the early-return cases. */
  size_t box_reuses;        /**< Positions reusing a Z-box. */
} datamunge_algorithms_ZSearchStats;

/** @brief Releases the arrays of @p stats (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_ZArrayStats_free(datamunge_algorithms_ZArrayStats* stats);
/** @brief Releases the arrays of @p stats (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_ZSearchStats_free(datamunge_algorithms_ZSearchStats* stats);

/** @brief Z-array of the bytes of @p s with counters.
 *  @param s The bytes.
 *  @param out Receives the result; release with datamunge_algorithms_ZArrayStats_free().
 *  @return DATAMUNGE_NO_MEMORY on allocation failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_z_array_stats(datamunge_text s,
                                                                    datamunge_algorithms_ZArrayStats* out);

/** @brief Per-position trace of the Z-box loop.
 *
 *  Writes DATAMUNGE_ALGORITHMS_Z_TRACE_COLUMNS columns of `s.size` doubles, column-major
 *  (column k starts at `out + k * s.size`): position, symbol_code, z, seed, left_before,
 *  right_before, left_after, right_after, comparisons.
 *  @param s The bytes.
 *  @param out Caller buffer of 9 * s.size doubles.
 *  @return DATAMUNGE_NO_MEMORY on allocation failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_z_array_trace(datamunge_text s, double* out);

/** @brief Every (overlapping) occurrence of @p pattern in @p text via a virtual
 *         pattern + sentinel + text sequence; an empty pattern matches at 0..text.size.
 *  @param text The text.
 *  @param pattern The pattern.
 *  @param out Receives the result; release with datamunge_algorithms_ZSearchStats_free().
 *  @return DATAMUNGE_LENGTH_ERROR if the virtual length overflows, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_z_search_stats(datamunge_text text, datamunge_text pattern,
                                                                     datamunge_algorithms_ZSearchStats* out);

/** @brief Aggregated search counters of each pattern over text records.
 *
 *  For pattern p, row p of the column-major output (column k at `out + k * npatterns`) holds
 *  records, text_bytes, matches, matched_records, comparisons, processed_symbols,
 *  comparison_bound (sum of 2 * (processed - 1)) and box_reuses.
 *  @param texts Records (@p nrows).
 *  @param valid Validity flags of @p texts (nonzero = present), or NULL for no nulls.
 *  @param nrows Number of records.
 *  @param patterns Patterns (@p npatterns).
 *  @param npatterns Number of patterns.
 *  @param out Caller buffer of 8 * npatterns doubles.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null record, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_z_search_summary(const datamunge_text* texts,
                                                                       const uint8_t* valid, size_t nrows,
                                                                       const datamunge_text* patterns,
                                                                       size_t npatterns, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_Z_ALGORITHM_H */
