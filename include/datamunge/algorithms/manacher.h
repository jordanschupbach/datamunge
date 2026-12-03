/** @file manacher.h
 *  @brief Manacher's linear-time longest palindromic substring over arbitrary bytes, using a
 *         tagged transform (guards 257/258, separator 256), with optional capture of every
 *         center decision and symbol comparison.
 *
 *  C++: datamunge/algorithms/manacher.hpp wraps this API (datamunge::algorithms::longest_palindrome,
 *  palindrome_radii, manacher_analyze, manacher_trace, manacher_symbol_label).
 */
#ifndef DATAMUNGE_ALGORITHMS_MANACHER_H
#define DATAMUNGE_ALGORITHMS_MANACHER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Longest palindrome location in original bytes (C++: PalindromeResult). */
typedef struct datamunge_algorithms_PalindromeResult {
  size_t start;  /**< Byte start (0 when empty). */
  size_t length; /**< Byte length. */
} datamunge_algorithms_PalindromeResult;

/** @brief Operation counts (C++: ManacherWork). */
typedef struct datamunge_algorithms_ManacherWork {
  size_t centers;          /**< Centers visited, 2n+1. */
  size_t mirror_reuses;    /**< Centers using a capped mirror radius. */
  size_t comparisons;      /**< Symbol comparisons. */
  size_t expansions;       /**< Successful expansions. */
  size_t frontier_updates; /**< Advances of the right frontier. */
  size_t best_updates;     /**< Strict best improvements. */
} datamunge_algorithms_ManacherWork;

/** @brief Radii and result. Release with datamunge_algorithms_ManacherAnalysis_free(). */
typedef struct datamunge_algorithms_ManacherAnalysis {
  size_t* radii;                                 /**< 2n+3 transformed radii (library-allocated). */
  size_t radius_count;                           /**< 2n+3. */
  datamunge_algorithms_PalindromeResult longest; /**< First strict maximum. */
  size_t best_center;                            /**< Transformed best center, 0 if none. */
  datamunge_algorithms_ManacherWork work;        /**< Operation counts. */
} datamunge_algorithms_ManacherAnalysis;

/** @brief One symbol comparison (C++: ManacherComparison). */
typedef struct datamunge_algorithms_ManacherComparison {
  size_t center;    /**< Scanned center. */
  size_t radius;    /**< Radius before the test. */
  size_t left;      /**< Left index compared. */
  size_t right;     /**< Right index compared. */
  int left_symbol;  /**< Left symbol. */
  int right_symbol; /**< Right symbol. */
  bool equal;       /**< Outcome. */
} datamunge_algorithms_ManacherComparison;

/** @brief One center visit (C++: ManacherCenter). */
typedef struct datamunge_algorithms_ManacherCenter {
  size_t index;          /**< Transformed center. */
  size_t center_before;  /**< Frontier center before. */
  size_t right_before;   /**< Frontier endpoint before. */
  bool reused;           /**< index < right_before. */
  size_t mirror;         /**< Mirror index, SIZE_MAX when not reused. */
  size_t mirror_radius;  /**< Mirror radius read, 0 when not reused. */
  size_t bound;          /**< right_before - index cap, 0 when not reused. */
  size_t initial;        /**< Initial radius. */
  size_t final_radius;   /**< Final radius (C++: final). */
  bool frontier_updated; /**< Frontier advanced. */
  size_t center_after;   /**< Frontier center after. */
  size_t right_after;    /**< Frontier endpoint after. */
  bool new_best;         /**< Strict best improvement. */
} datamunge_algorithms_ManacherCenter;

/** @brief Complete record. Release with datamunge_algorithms_ManacherTrace_free(). */
typedef struct datamunge_algorithms_ManacherTrace {
  char* input;                                         /**< Copy of the bytes (NUL-terminated). */
  size_t input_size;                                   /**< Byte count. */
  int* symbols;                                        /**< Transformed symbols, 2n+3. */
  size_t symbol_count;                                 /**< 2n+3. */
  datamunge_algorithms_ManacherCenter* centers;        /**< Center visits. */
  size_t center_count;                                 /**< Number of centers. */
  datamunge_algorithms_ManacherComparison* comparisons; /**< Every comparison. */
  size_t comparison_count;                             /**< Number of comparisons. */
  datamunge_algorithms_ManacherAnalysis analysis;      /**< Result. */
  size_t captured_entries;                             /**< Logical capture count. */
} datamunge_algorithms_ManacherTrace;

/** @brief Runs Manacher's algorithm.
 *  @param s Bytes.
 *  @param n Byte count.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Manacher: transform overflow", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_manacher_analyze(const char* s, size_t n,
                                                                       datamunge_algorithms_ManacherAnalysis* out);

/** @brief The same run with complete capture.
 *  @param s Bytes.
 *  @param n Byte count.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Manacher: capture quota", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_manacher_trace(const char* s, size_t n, size_t max_entries,
                                                                     datamunge_algorithms_ManacherTrace* out);

/** @brief Label of a transformed symbol: "separator", "left guard", "right guard" or "byte0xHH".
 *  @param symbol Symbol 0..258.
 *  @param buffer Receives the NUL-terminated label (at least 12 bytes).
 *  @param size Buffer size.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Manacher: symbol outside byte/tag domain");
 *          DATAMUNGE_LENGTH_ERROR if the buffer is too small. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_manacher_symbol_label(int symbol, char* buffer, size_t size);

/** @brief Releases an analysis' members and zeroes it (NULL ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_ManacherAnalysis_free(datamunge_algorithms_ManacherAnalysis* analysis);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ManacherTrace_free(datamunge_algorithms_ManacherTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MANACHER_H */
