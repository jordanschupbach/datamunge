/** @file kmp.h
 *  @brief Knuth-Morris-Pratt byte search with work counts and complete comparison capture.
 *
 *  C++: datamunge/algorithms/kmp.hpp wraps this API (datamunge::algorithms::kmp_prefix_function,
 *  kmp_search, kmp_search_analyze, kmp_search_trace).
 *
 *  Reference: D. E. Knuth, J. H. Morris and V. R. Pratt (1977), Fast pattern matching in strings,
 *  SIAM J. Computing 6(2), 323-350.
 */
#ifndef DATAMUNGE_ALGORITHMS_KMP_H
#define DATAMUNGE_ALGORITHMS_KMP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Producing phase of a comparison. */
typedef enum datamunge_algorithms_KMPPhase {
  DATAMUNGE_ALGORITHMS_KMP_PREFIX = 0, /**< Prefix-table construction. */
  DATAMUNGE_ALGORITHMS_KMP_TEXT = 1    /**< Text scan. */
} datamunge_algorithms_KMPPhase;

/** @brief Comparison site. */
typedef enum datamunge_algorithms_KMPSite {
  DATAMUNGE_ALGORITHMS_KMP_WHILE = 0, /**< Mismatch-loop comparison. */
  DATAMUNGE_ALGORITHMS_KMP_EXTEND = 1 /**< Final extension comparison. */
} datamunge_algorithms_KMPSite;

/** @brief One byte comparison. */
typedef struct datamunge_algorithms_KMPComparison {
  datamunge_algorithms_KMPPhase phase; /**< Phase. */
  datamunge_algorithms_KMPSite site;   /**< Site. */
  size_t index;                        /**< Source byte position. */
  size_t border;                       /**< Pattern position before the test. */
  unsigned char source_byte;           /**< Source byte. */
  unsigned char pattern_byte;          /**< Pattern byte. */
  bool equal;                          /**< Result. */
} datamunge_algorithms_KMPComparison;

/** @brief Work counters. */
typedef struct datamunge_algorithms_KMPWork {
  size_t prefix_comparisons; /**< Prefix-construction byte tests. */
  size_t text_comparisons;   /**< Text-scan byte tests. */
  size_t prefix_fallbacks;   /**< Prefix mismatch fallbacks. */
  size_t text_fallbacks;     /**< Text mismatch fallbacks. */
  size_t match_resets;       /**< Full-match realignments. */
} datamunge_algorithms_KMPWork;

/** @brief Matches and work. Release with datamunge_algorithms_KMPSearchAnalysis_free(). */
typedef struct datamunge_algorithms_KMPSearchAnalysis {
  size_t* matches;                   /**< Ascending match starts (overlaps kept). */
  size_t match_count;                /**< Number of matches. */
  datamunge_algorithms_KMPWork work; /**< Work. */
} datamunge_algorithms_KMPSearchAnalysis;

/** @brief Complete search history. Release with datamunge_algorithms_KMPSearchTrace_free(). */
typedef struct datamunge_algorithms_KMPSearchTrace {
  size_t* prefix;                                  /**< Prefix table (empty on the early exit). */
  size_t prefix_size;                              /**< Table length. */
  size_t* matches;                                 /**< Ascending match starts. */
  size_t match_count;                              /**< Number of matches. */
  datamunge_algorithms_KMPWork work;               /**< Work. */
  datamunge_algorithms_KMPComparison* comparisons; /**< Prefix then text comparisons. */
  size_t comparison_count;                         /**< Number of comparisons. */
  size_t captured_entries;                         /**< Logical byte/table/comparison/match entries. */
} datamunge_algorithms_KMPSearchTrace;

/** @brief KMP failure function.
 *  @param pattern Pattern bytes.
 *  @param out Receives pattern.size entries (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("KMP count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kmp_prefix_function(datamunge_text pattern, size_t* out);

/** @brief All (overlapping) match starts of @p pattern in @p text; an empty pattern matches nothing.
 *  @param text Text bytes.
 *  @param pattern Pattern bytes.
 *  @param matches Receives the starts (release with datamunge_free()).
 *  @param count Receives the number of starts.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kmp_search(datamunge_text text, datamunge_text pattern,
                                                                 size_t** matches, size_t* count);

/** @brief Matches plus work counters.
 *  @param text Text bytes.
 *  @param pattern Pattern bytes.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kmp_search_analyze(datamunge_text text, datamunge_text pattern,
                                                                         datamunge_algorithms_KMPSearchAnalysis* out);

/** @brief Matches, prefix table and every comparison.
 *  @param text Text bytes.
 *  @param pattern Pattern bytes.
 *  @param max_entries Logical entry ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("KMP trace quota", "KMP count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kmp_search_trace(datamunge_text text, datamunge_text pattern,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_KMPSearchTrace* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_KMPSearchAnalysis_free(datamunge_algorithms_KMPSearchAnalysis* analysis);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KMPSearchTrace_free(datamunge_algorithms_KMPSearchTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KMP_H */
