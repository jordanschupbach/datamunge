/** @file nysiis.h
 *  @brief Legacy NYSIIS byte rules, rewrite observations and cohort counts (C++: nysiis.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_NYSIIS_H
#define DATAMUNGE_ALGORITHMS_NYSIIS_H

#include <stdbool.h>
#include <stdint.h>
#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief One rewrite observation. All byte views are borrowed for the callback duration. */
typedef struct datamunge_algorithms_NysiisStep {
  datamunge_text stage;  /**< Prefix, suffix, first, interior or cleanup. */
  datamunge_text rule;   /**< Matched rule, or the producer's none/literal label. */
  size_t begin;         /**< First consumed byte, or zero outside the first/interior stages. */
  size_t end;           /**< Exclusive end of consumption, or zero outside those stages. */
  datamunge_text before; /**< Working name or key before the decision. */
  datamunge_text after;  /**< Working name or key after the decision. */
  datamunge_text token;  /**< Replacement or candidate key bytes. */
  bool appended;        /**< Whether a first/interior token was appended. */
} datamunge_algorithms_NysiisStep;

/** @brief Receive an actual rewrite decision.
 *  @param userdata Caller-supplied context.
 *  @param step Borrowed decision record.
 *  @return DATAMUNGE_OK to continue or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_NysiisObserver)(
    void* userdata, const datamunge_algorithms_NysiisStep* step);

/** @brief Owned encoder output. Byte lengths exclude trailing NUL terminators. */
typedef struct datamunge_algorithms_NysiisRun {
  datamunge_text key;       /**< Final untruncated key. */
  datamunge_text uppercase; /**< Original bytes uppercased, present for a traced nonempty input. */
  datamunge_text rewritten; /**< Name after prefix and suffix rewrites, present when traced and nonempty. */
  size_t input_bytes;      /**< Original byte count. */
  size_t interior_tokens; /**< Number of interior rewrite tokens considered. */
  size_t suppressed_tokens; /**< Number of whole tokens skipped owing to their last byte. */
  size_t captured_entries; /**< Logical history size, zero for an ordinary encoding. */
} datamunge_algorithms_NysiisRun;

/** @brief Encode arbitrary bytes using the current C locale, without filtering or truncation.
 *  @param name Borrowed byte string, including embedded NULs.
 *  @param out Receives the run on success. Release with datamunge_algorithms_NysiisRun_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nysiis(datamunge_text name, datamunge_algorithms_NysiisRun* out);

/** @brief Encode and count the full logical history, emitting the actual decisions to an optional observer.
 *  @param name Borrowed byte string.
 *  @param max_entries Maximum retained bytes plus one per record, or zero for no policy cap.
 *  @param observer Optional callback.
 *  @param userdata Context passed to the callback.
 *  @param out Receives the run on success. Release with datamunge_algorithms_NysiisRun_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nysiis_trace(
    datamunge_text name, size_t max_entries, datamunge_algorithms_NysiisObserver observer, void* userdata,
    datamunge_algorithms_NysiisRun* out);

/** @brief Free owned encoder text and reset the record.
 *  @param run Owned result, or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_NysiisRun_free(datamunge_algorithms_NysiisRun* run);

/** @brief Owned keys in input order and counts of equal-code pairs. */
typedef struct datamunge_algorithms_NysiisComparison {
  datamunge_text* soundex_keys; /**< One owned Soundex key per row. */
  datamunge_text* nysiis_keys;  /**< One owned NYSIIS key per row. */
  size_t count;               /**< Number of cohort rows. */
  size_t distinct_soundex;    /**< Number of distinct Soundex keys. */
  size_t distinct_nysiis;     /**< Number of distinct NYSIIS keys. */
  uint64_t equal_soundex_pairs; /**< Unordered pairs that share a Soundex key. */
  uint64_t equal_nysiis_pairs;  /**< Unordered pairs that share a NYSIIS key. */
} datamunge_algorithms_NysiisComparison;

/** @brief Compare canonical Soundex and NYSIIS code equality across a cohort.
 *  @param names Borrowed original strings.
 *  @param count Number of names.
 *  @param max_names Maximum row count, or zero for no policy cap.
 *  @param out Receives the owned result on success. Release with datamunge_algorithms_NysiisComparison_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for row or size limits, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nysiis_compare_names(
    const datamunge_text* names, size_t count, size_t max_names, datamunge_algorithms_NysiisComparison* out);

/** @brief Free comparison key arrays and reset the record.
 *  @param comparison Owned result, or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_NysiisComparison_free(datamunge_algorithms_NysiisComparison* comparison);

/** @brief Original illustrative 32-name cohort.
 *  @param count Receives the array length.
 *  @return Borrowed permanent array of NUL-terminated names. */
DATAMUNGE_C_API const char* const* datamunge_algorithms_nysiis_demo_names(size_t* count);

/** @brief Original six example names.
 *  @param count Receives the array length.
 *  @return Borrowed permanent array of NUL-terminated names. */
DATAMUNGE_C_API const char* const* datamunge_algorithms_nysiis_demo_examples(size_t* count);

DATAMUNGE_C_END
#endif
