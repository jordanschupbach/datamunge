/** @file bitap.h
 *  @brief Bytewise Shift-And (bitap) search with bounded substitutions and state traces.
 *
 *  Patterns are raw bytes of at most 63 bytes (one 64-bit state word per error level).
 *  Error level d accepts windows of the pattern length with at most d substitutions.
 *
 *  C++: datamunge/algorithms/bitap.hpp wraps this API.
 *
 *  Reference: Baeza-Yates and Gonnet (1992), A new approach to text searching, CACM 35(10);
 *  Wu and Manber (1992), Fast text searching allowing errors, CACM 35(10).
 */
#ifndef DATAMUNGE_ALGORITHMS_BITAP_H
#define DATAMUNGE_ALGORITHMS_BITAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One full-length window [begin, end) within the substitution budget. */
typedef struct datamunge_algorithms_BitapMatch {
  size_t begin;      /**< Inclusive first byte offset. */
  size_t end;        /**< Exclusive end offset. */
  int substitutions; /**< Minimum substitutions for this window. */
} datamunge_algorithms_BitapMatch;

/** @brief One consumed text byte (its states are in datamunge_algorithms_BitapTrace::states). */
typedef struct datamunge_algorithms_BitapStep {
  size_t position;    /**< Offset of the byte. */
  unsigned char byte; /**< The raw byte. */
} datamunge_algorithms_BitapStep;

/** @brief Matches and per-byte state snapshots. Release with datamunge_algorithms_BitapTrace_free(). */
typedef struct datamunge_algorithms_BitapTrace {
  datamunge_algorithms_BitapMatch* matches; /**< Overlapping matches in offset order. */
  size_t match_count;                       /**< Number of matches. */
  datamunge_algorithms_BitapStep* steps;    /**< One entry per consumed byte. */
  uint64_t* states;                         /**< step_count x (effective_budget + 1) state words. */
  size_t step_count;                        /**< Number of steps. */
  size_t bytes_scanned;                     /**< Bytes consumed (0 for an empty pattern). */
  size_t word_updates;                      /**< Error-level word updates. */
  int effective_budget;                     /**< Budget clamped into [0, pattern size]. */
} datamunge_algorithms_BitapTrace;

/** @brief First exact match start, 0 for an empty pattern, -1 if none or the pattern exceeds 63 bytes.
 *  @param text Text bytes.
 *  @param text_size Text length.
 *  @param pattern Pattern bytes.
 *  @param pattern_size Pattern length.
 *  @param out Receives the offset.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW ("bitap: matching offset exceeds long"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitap_search(const char* text, size_t text_size,
                                                                   const char* pattern, size_t pattern_size,
                                                                   long* out);

/** @brief Inclusive end offset of the first window with at most max_errors substitutions;
 *         0 for an empty pattern, -1 if none or the pattern exceeds 62 bytes.
 *  @param text Text bytes.
 *  @param text_size Text length.
 *  @param pattern Pattern bytes.
 *  @param pattern_size Pattern length.
 *  @param max_errors Substitution budget (clamped into [0, pattern size]).
 *  @param out Receives the offset.
 *  @return As datamunge_algorithms_bitap_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitap_fuzzy_search(const char* text, size_t text_size,
                                                                         const char* pattern, size_t pattern_size,
                                                                         int max_errors, long* out);

/** @brief Every window with at most max_substitutions substitutions (an empty pattern matches
 *         at every offset 0..text_size).
 *  @param text Text bytes.
 *  @param text_size Text length.
 *  @param pattern Pattern bytes.
 *  @param pattern_size Pattern length.
 *  @param max_substitutions Budget (clamped into [0, pattern size]).
 *  @param out Receives the matches (datamunge_alloc; release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("bitap: pattern exceeds 63 bytes");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitap_matches(const char* text, size_t text_size,
                                                                    const char* pattern, size_t pattern_size,
                                                                    int max_substitutions,
                                                                    datamunge_algorithms_BitapMatch** out,
                                                                    size_t* count);

/** @brief The matches together with every post-update state.
 *  @param text Text bytes.
 *  @param text_size Text length.
 *  @param pattern Pattern bytes.
 *  @param pattern_size Pattern length.
 *  @param max_substitutions Budget (clamped into [0, pattern size]).
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_bitap_matches(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitap_trace(const char* text, size_t text_size,
                                                                  const char* pattern, size_t pattern_size,
                                                                  int max_substitutions,
                                                                  datamunge_algorithms_BitapTrace* out);

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BitapTrace_free(datamunge_algorithms_BitapTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BITAP_H */
