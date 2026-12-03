/** @file match_rating.h
 *  @brief Western Airlines Match Rating Approach (MRA): name codices (uppercase letters, vowels
 *         and doubled letters removed after the first, trimmed to first 3 + last 3) and the
 *         two-pass cancellation comparison, with optional capture of every decision.
 *
 *  C++: datamunge/algorithms/match_rating.hpp wraps this API (datamunge::algorithms::match_rating_codex,
 *  match_rating_codex_analyze, match_rating_codex_trace, match_rating_comparison, match_rating_analyze,
 *  match_rating_trace, match_rating_demo_pairs). Letters are classified with isalpha/toupper of the
 *  current C locale; the space byte is never a letter.
 */
#ifndef DATAMUNGE_ALGORITHMS_MATCH_RATING_H
#define DATAMUNGE_ALGORITHMS_MATCH_RATING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Verdict (C++: MatchRatingResult). */
typedef struct datamunge_algorithms_MatchRatingResult {
  bool comparable; /**< False when codex lengths differ by 3 or more (other fields 0). */
  int similarity;  /**< 6 minus the larger unmatched count. */
  int min_rating;  /**< Threshold from the combined codex length (5/4/3/2). */
  bool match;      /**< comparable and similarity >= min_rating. */
} datamunge_algorithms_MatchRatingResult;

/** @brief Codex phases. Release with datamunge_algorithms_MatchRatingCodexAnalysis_free(). */
typedef struct datamunge_algorithms_MatchRatingCodexAnalysis {
  char* normalized;       /**< Uppercase letters (NUL-terminated, library-allocated). */
  size_t normalized_size; /**< Length of normalized. */
  char* stripped;         /**< Kept letters before trimming (NUL-terminated, library-allocated). */
  size_t stripped_size;   /**< Length of stripped. */
  char codex[7];          /**< Final codex, at most 6 letters (NUL-terminated). */
  size_t codex_size;      /**< Length of codex. */
} datamunge_algorithms_MatchRatingCodexAnalysis;

/** @brief One raw-byte decision (C++: MatchRatingCodexStep). */
typedef struct datamunge_algorithms_MatchRatingCodexStep {
  size_t index;           /**< Byte position. */
  unsigned char raw;      /**< Original byte. */
  bool alphabetic;        /**< Letter test. */
  unsigned char upper;    /**< Uppercase letter, 0 for non-letters. */
  unsigned char previous; /**< Previous uppercase letter. */
  bool first;             /**< No previous letter. */
  bool kept;              /**< Kept-letter decision. */
  size_t before;          /**< Stripped length before. */
  size_t after;           /**< Stripped length after. */
} datamunge_algorithms_MatchRatingCodexStep;

/** @brief Codex record. Release with datamunge_algorithms_MatchRatingCodexTrace_free(). */
typedef struct datamunge_algorithms_MatchRatingCodexTrace {
  char* input;                                         /**< Copy of the name (NUL-terminated). */
  size_t input_size;                                   /**< Name length. */
  datamunge_algorithms_MatchRatingCodexAnalysis analysis; /**< Phases. */
  datamunge_algorithms_MatchRatingCodexStep* steps;    /**< One per byte. */
  size_t step_count;                                   /**< Number of steps. */
  size_t captured_entries;                             /**< Logical capture count of this codex. */
} datamunge_algorithms_MatchRatingCodexTrace;

/** @brief Comparison phases (C++: MatchRatingAnalysis); no allocations. */
typedef struct datamunge_algorithms_MatchRatingAnalysis {
  datamunge_algorithms_MatchRatingResult result; /**< Verdict. */
  char codex_a[7];    /**< First codex. */
  char codex_b[7];    /**< Second codex. */
  char residual_a[7]; /**< First residual after forward cancellation. */
  char residual_b[7]; /**< Second residual after forward cancellation. */
  int unmatched_a;    /**< First unmatched count after the reverse pass. */
  int unmatched_b;    /**< Second unmatched count after the reverse pass. */
} datamunge_algorithms_MatchRatingAnalysis;

/** @brief One cancellation decision (C++: MatchRatingCancellation). */
typedef struct datamunge_algorithms_MatchRatingCancellation {
  bool reverse;    /**< Reverse residual pass. */
  size_t index;    /**< Offset from the scanning end. */
  unsigned char a; /**< First byte (0 when absent). */
  unsigned char b; /**< Second byte (0 when absent). */
  bool equal;      /**< Equality. */
  size_t before_a; /**< First count before. */
  size_t before_b; /**< Second count before. */
  size_t after_a;  /**< First count after. */
  size_t after_b;  /**< Second count after. */
} datamunge_algorithms_MatchRatingCancellation;

/** @brief Pair record. Release with datamunge_algorithms_MatchRatingTrace_free(). */
typedef struct datamunge_algorithms_MatchRatingTrace {
  datamunge_algorithms_MatchRatingCodexTrace a;          /**< First codex execution. */
  datamunge_algorithms_MatchRatingCodexTrace b;          /**< Second codex execution. */
  datamunge_algorithms_MatchRatingAnalysis analysis;     /**< Comparison. */
  datamunge_algorithms_MatchRatingCancellation cancellations[12]; /**< Forward then reverse decisions. */
  size_t cancellation_count;                             /**< Number of cancellations. */
  size_t captured_entries;                               /**< Shared logical count. */
} datamunge_algorithms_MatchRatingTrace;

/** @brief A demonstration name pair. */
typedef struct datamunge_algorithms_MatchRatingPair {
  const char* first;  /**< First name. */
  const char* second; /**< Second name. */
} datamunge_algorithms_MatchRatingPair;

/** @brief Codex phases of a name.
 *  @param name Bytes.
 *  @param n Byte count.
 *  @param out Receives the phases (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_match_rating_codex_analyze(
    const char* name, size_t n, datamunge_algorithms_MatchRatingCodexAnalysis* out);

/** @brief Codex with capture.
 *  @param name Bytes.
 *  @param n Byte count.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("MRA complete capture"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_match_rating_codex_trace(
    const char* name, size_t n, size_t max_entries, datamunge_algorithms_MatchRatingCodexTrace* out);

/** @brief Compares two names.
 *  @param a First name.
 *  @param na First length.
 *  @param b Second name.
 *  @param nb Second length.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_match_rating_analyze(const char* a, size_t na, const char* b,
                                                                           size_t nb,
                                                                           datamunge_algorithms_MatchRatingAnalysis* out);

/** @brief Comparison with capture.
 *  @param a First name.
 *  @param na First length.
 *  @param b Second name.
 *  @param nb Second length.
 *  @param max_entries Shared logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("MRA complete capture"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_match_rating_trace(const char* a, size_t na, const char* b,
                                                                         size_t nb, size_t max_entries,
                                                                         datamunge_algorithms_MatchRatingTrace* out);

/** @brief Demonstration name pairs.
 *  @param count Receives the number of pairs.
 *  @return Static array. */
DATAMUNGE_C_API const datamunge_algorithms_MatchRatingPair* datamunge_algorithms_match_rating_demo_pairs(size_t* count);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MatchRatingCodexAnalysis_free(datamunge_algorithms_MatchRatingCodexAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MatchRatingCodexTrace_free(datamunge_algorithms_MatchRatingCodexTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MatchRatingTrace_free(datamunge_algorithms_MatchRatingTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MATCH_RATING_H */
