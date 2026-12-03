/** @file boyer_moore.h
 *  @brief Boyer-Moore byte-string search (bad-character and strong good-suffix rules), with
 *         preprocessing tables and an optional record of every alignment.
 *
 *  C++: datamunge/algorithms/boyer_moore.hpp wraps this API (datamunge::algorithms::boyer_moore_tables,
 *  boyer_moore_search, boyer_moore_trace).
 *
 *  References: R. S. Boyer and J. S. Moore (1977), A fast string searching algorithm,
 *  doi:10.1145/359842.359859; strong good-suffix preprocessing after Knuth, Morris and Pratt (1977).
 */
#ifndef DATAMUNGE_ALGORITHMS_BOYER_MOORE_H
#define DATAMUNGE_ALGORITHMS_BOYER_MOORE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Preprocessing tables. Release with datamunge_algorithms_BoyerMooreTables_free(). */
typedef struct datamunge_algorithms_BoyerMooreTables {
  ptrdiff_t last[256];     /**< Rightmost pattern index per byte, or -1 (all zero if never populated). */
  ptrdiff_t* good_suffix;  /**< Strong good-suffix shifts indexed 0..pattern length (library-allocated). */
  size_t good_suffix_count; /**< Pattern length + 1, or 0 if the tables were not built. */
} datamunge_algorithms_BoyerMooreTables;

/** @brief One visited alignment. */
typedef struct datamunge_algorithms_BoyerMooreAlignment {
  size_t position;              /**< Pattern start offset in the text. */
  size_t mismatch_index;        /**< Mismatching pattern index, or the pattern length after a full match. */
  size_t matched_suffix_length; /**< Equal trailing bytes before the mismatch. */
  unsigned char text_byte;      /**< Mismatching text byte, 0 on a full match. */
  ptrdiff_t bad_character_shift; /**< j - last[c] (may be negative); 0 on a full match. */
  ptrdiff_t good_suffix_shift;  /**< good_suffix[j + 1], or good_suffix[0] on a full match. */
  size_t shift;                 /**< Chosen positive shift. */
  size_t comparisons;           /**< Byte comparisons in this alignment. */
  bool matched;                 /**< Whether the whole pattern matched. */
} datamunge_algorithms_BoyerMooreAlignment;

/** @brief Tables, matches and visited alignments of one search.
 *  Release with datamunge_algorithms_BoyerMooreTrace_free(). */
typedef struct datamunge_algorithms_BoyerMooreTrace {
  datamunge_algorithms_BoyerMooreTables tables;      /**< Preprocessing tables. */
  size_t* matches;                                    /**< Overlapping occurrence starts, ascending. */
  size_t match_count;                                 /**< Number of matches. */
  datamunge_algorithms_BoyerMooreAlignment* alignments; /**< Visited alignments in order. */
  size_t alignment_count;                             /**< Number of alignments. */
  size_t text_size;                                   /**< Text length in bytes. */
  size_t pattern_size;                                /**< Pattern length in bytes. */
  size_t comparisons;                                 /**< Total byte comparisons. */
} datamunge_algorithms_BoyerMooreTrace;

/** @brief Builds the bad-character and strong good-suffix tables.
 *  @param pattern Pattern bytes.
 *  @param out Receives the tables (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR if the pattern is longer than PTRDIFF_MAX - 1;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_boyer_moore_tables(datamunge_text pattern,
                                                                         datamunge_algorithms_BoyerMooreTables* out);

/** @brief Releases the shift table and zeroes the tables (NULL is ignored).
 *  @param tables The tables. */
DATAMUNGE_C_API void datamunge_algorithms_BoyerMooreTables_free(datamunge_algorithms_BoyerMooreTables* tables);

/** @brief All overlapping occurrences of @p pattern in @p text (none for an empty pattern).
 *  @param text Text bytes.
 *  @param pattern Pattern bytes.
 *  @param matches Receives the ascending starts (library-allocated, release with datamunge_free(); may be NULL when empty).
 *  @param count Receives the number of matches.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR (as datamunge_algorithms_boyer_moore_tables()), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_boyer_moore_search(datamunge_text text, datamunge_text pattern,
                                                                         size_t** matches, size_t* count);

/** @brief The same search, recording tables and every alignment.
 *  @param text Text bytes.
 *  @param pattern Pattern bytes.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW if the comparison counter would
 *          wrap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_boyer_moore_trace(datamunge_text text, datamunge_text pattern,
                                                                        datamunge_algorithms_BoyerMooreTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BoyerMooreTrace_free(datamunge_algorithms_BoyerMooreTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BOYER_MOORE_H */
