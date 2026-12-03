/** @file string_search_extra.h
 *  @brief Instrumented Boyer-Moore-Horspool and Zhu-Takaoka exact search, naive baselines and
 *         record-wise corpus comparisons over bytes.
 *
 *  C++: datamunge/algorithms/string_search_extra.hpp wraps this API (the ZhuTakaoka class keeps
 *  its tables; DataFrame assembly stays C++).
 *
 *  References: R. N. Horspool (1980), Practical fast searching in strings, SPE 10(6);
 *  R. F. Zhu and T. Takaoka (1987), On improving the average case of the Boyer-Moore string
 *  matching algorithm, J. Inf. Process. 10(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_STRING_SEARCH_EXTRA_H
#define DATAMUNGE_ALGORITHMS_STRING_SEARCH_EXTRA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Entries of a Zhu-Takaoka digram table (256 x 256). */
#define DATAMUNGE_ALGORITHMS_ZT_DIGRAM_SIZE 65536
/** @brief Numeric columns of datamunge_algorithms_string_search_comparison(). */
#define DATAMUNGE_ALGORITHMS_SEARCH_COMPARISON_COLUMNS 6

/** @brief Match positions and scan work. */
typedef struct datamunge_algorithms_StringSearchScan {
  size_t* positions;  /**< Sorted offsets, overlaps included (library-allocated; NULL when none). */
  size_t count;       /**< Number of positions. */
  size_t comparisons; /**< Byte equality tests, failures included. */
  size_t alignments;  /**< Pattern windows visited. */
} datamunge_algorithms_StringSearchScan;

/** @brief One visited Horspool window. */
typedef struct datamunge_algorithms_HorspoolAlignment {
  size_t position;              /**< Window start. */
  size_t matched_suffix_length; /**< Equal trailing bytes, or m on a full match. */
  size_t mismatch_index;        /**< Failed pattern index, or m on a full match. */
  size_t comparisons;           /**< Equality tests in this window. */
  unsigned char ending_byte;    /**< Last text byte of the window (the shift key). */
  size_t shift;                 /**< Selected table shift. */
  int matched;                  /**< 1 if all m bytes matched. */
} datamunge_algorithms_HorspoolAlignment;

/** @brief Borrowed Zhu-Takaoka matcher: pattern and tables from datamunge_algorithms_zhu_takaoka_tables(). */
typedef struct datamunge_algorithms_ZhuTakaoka {
  datamunge_text pattern; /**< Pattern bytes. */
  const int* digram;      /**< 65536 digram shifts (first * 256 + last), or NULL when m < 2. */
  const int* suffix;      /**< m good-suffix shifts, or NULL when m < 2. */
} datamunge_algorithms_ZhuTakaoka;

/** @brief One visited Zhu-Takaoka window (trace row). */
typedef struct datamunge_algorithms_ZhuTakaokaStep {
  size_t offset;         /**< Window start. */
  size_t matched_suffix; /**< Equal trailing bytes. */
  size_t comparisons;    /**< Equality tests in this window. */
  int match;             /**< 1 on a full match. */
  size_t digram_shift;   /**< Bad-digram shift (0 on a match or when m == 1). */
  size_t suffix_shift;   /**< Good-suffix shift. */
  size_t advance;        /**< max(digram_shift, suffix_shift). */
} datamunge_algorithms_ZhuTakaokaStep;

/** @brief Releases the positions of @p scan (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_StringSearchScan_free(datamunge_algorithms_StringSearchScan* scan);

/** @brief Horspool bad-character shifts: m for absent bytes, m - 1 - i for the last i < m - 1.
 *  @param pattern The pattern.
 *  @param out Receives 256 shifts. */
DATAMUNGE_C_API void datamunge_algorithms_horspool_shifts(datamunge_text pattern, size_t out[256]);

/** @brief Horspool scan with optional per-window records (an empty pattern matches nowhere).
 *  @param text The text.
 *  @param pattern The pattern.
 *  @param shifts Table from datamunge_algorithms_horspool_shifts() for @p pattern.
 *  @param scan Receives positions and counters; free with datamunge_algorithms_StringSearchScan_free().
 *  @param alignments If non-NULL, receives library-allocated window records (free with datamunge_free()).
 *  @param alignment_count Receives the number of records (may be NULL when @p alignments is NULL).
 *  @return DATAMUNGE_OVERFLOW if the comparison counter would wrap, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_horspool_scan(
    datamunge_text text, datamunge_text pattern, const size_t shifts[256], datamunge_algorithms_StringSearchScan* scan,
    datamunge_algorithms_HorspoolAlignment** alignments, size_t* alignment_count);

/** @brief Naive left-to-right scan (an empty pattern matches nowhere).
 *  @param text The text.
 *  @param pattern The pattern.
 *  @param scan Receives positions and counters.
 *  @return DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_naive_scan(datamunge_text text, datamunge_text pattern,
                                                                 datamunge_algorithms_StringSearchScan* scan);

/** @brief Builds Zhu-Takaoka tables for @p pattern (nothing is written when it is shorter than 2
 *         or either buffer is NULL, which only validates the length).
 *  @param pattern The pattern (at most INT_MAX bytes).
 *  @param digram Caller buffer of 65536 ints, or NULL.
 *  @param suffix Caller buffer of pattern.size ints, or NULL.
 *  @return DATAMUNGE_LENGTH_ERROR for a pattern over INT_MAX bytes, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zhu_takaoka_tables(datamunge_text pattern, int* digram,
                                                                         int* suffix);

/** @brief Zhu-Takaoka scan with optional trace rows.
 *  @param zt The matcher.
 *  @param text The text.
 *  @param scan Receives positions and counters.
 *  @param steps If non-NULL, receives library-allocated trace rows (free with datamunge_free()).
 *  @param step_count Receives the number of rows (may be NULL when @p steps is NULL).
 *  @return DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ZhuTakaoka_scan(const datamunge_algorithms_ZhuTakaoka* zt,
                                                                      datamunge_text text,
                                                                      datamunge_algorithms_StringSearchScan* scan,
                                                                      datamunge_algorithms_ZhuTakaokaStep** steps,
                                                                      size_t* step_count);

/** @brief Digram shifts for every (a, b) pair of @p alphabet bytes, row-major over (a, b).
 *  @param zt The matcher.
 *  @param alphabet Bytes (k of them).
 *  @param out Caller buffer of 3 * k * k doubles, column-major: first_byte, last_byte, shift.
 *  @return DATAMUNGE_INVALID_ARGUMENT if the pattern has fewer than two bytes. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ZhuTakaoka_digram_table(const datamunge_algorithms_ZhuTakaoka* zt,
                                                                              datamunge_text alphabet, double* out);

/** @brief Naive, Horspool and Zhu-Takaoka work over text records, three rows per pattern.
 *
 *  Row 3p + k (k = 0 naive, 1 Horspool, 2 Zhu-Takaoka) of the column-major output (column c at
 *  out + c * 3 * npatterns) holds records, bytes, matches, alignments, comparisons and
 *  agrees_with_naive (1 when every record's positions equal the naive ones).
 *  @param texts Records (@p nrows).
 *  @param valid Validity flags (nonzero = present), or NULL.
 *  @param nrows Records.
 *  @param patterns Patterns.
 *  @param npatterns Number of patterns.
 *  @param out Caller buffer of 18 * npatterns doubles.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null record, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_string_search_comparison(const datamunge_text* texts,
                                                                               const uint8_t* valid, size_t nrows,
                                                                               const datamunge_text* patterns,
                                                                               size_t npatterns, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRING_SEARCH_EXTRA_H */
