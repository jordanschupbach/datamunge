/** @file rabin_karp.h
 *  @brief Exact byte matching with a checked modular rolling hash, counted work and optional
 *         per-window records.
 *
 *  C++: datamunge/algorithms/rabin_karp.hpp wraps this API (datamunge::algorithms::rabin_karp_run,
 *  rabin_karp_trace, rabin_karp_search).
 *
 *  Reference: Karp and Rabin (1987), Efficient randomized pattern-matching algorithms.
 */
#ifndef DATAMUNGE_ALGORITHMS_RABIN_KARP_H
#define DATAMUNGE_ALGORITHMS_RABIN_KARP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Hash parameters and caps (C++ defaults 1000000007, 256, 10000000, 1000000; zero
 *         disables a cap). */
typedef struct datamunge_algorithms_RabinKarpOptions {
  uint32_t modulus;         /**< At least two. */
  uint32_t base;            /**< In [1, modulus). */
  size_t max_operations;    /**< Hash updates + visited windows + byte comparisons. */
  size_t max_trace_entries; /**< Retained window records. */
} datamunge_algorithms_RabinKarpOptions;

/** @brief One visited window. */
typedef struct datamunge_algorithms_RabinKarpWindow {
  size_t start;          /**< Byte offset. */
  uint64_t hash;         /**< Rolling hash of the window. */
  bool candidate;        /**< Hash equals the pattern hash. */
  bool matched;          /**< Bytes verified equal. */
  size_t compared_bytes; /**< Byte comparisons, including a failing one. */
} datamunge_algorithms_RabinKarpWindow;

/** @brief Matches, hashes and counters. Release with datamunge_algorithms_RabinKarpResult_free(). */
typedef struct datamunge_algorithms_RabinKarpResult {
  size_t* matches;                               /**< Ascending match offsets. */
  size_t match_count;                            /**< Number of matches. */
  datamunge_algorithms_RabinKarpWindow* windows; /**< Window records (trace only). */
  size_t window_count;                           /**< Number of records. */
  uint64_t pattern_hash;                         /**< Pattern hash (0 if no hashing). */
  uint64_t high;                                 /**< base^(m-1) mod modulus (0 if no hashing). */
  size_t visited_windows;                        /**< Windows considered. */
  size_t hash_updates;                           /**< Horner, power and rolling updates. */
  size_t compared_bytes;                         /**< Verification byte comparisons. */
  size_t operations;                             /**< Sum of the three counters. */
} datamunge_algorithms_RabinKarpResult;

/** @brief Finds every (overlapping) occurrence of @p pattern in @p text.
 *  An empty pattern matches all text_len + 1 positions; a longer pattern visits nothing.
 *  @param text Text bytes.
 *  @param text_len Text length.
 *  @param pattern Pattern bytes.
 *  @param pattern_len Pattern length.
 *  @param options Hash parameters and caps.
 *  @param capture Whether to record windows.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rabin_karp: hash parameters");
 *          DATAMUNGE_LENGTH_ERROR ("rabin_karp: work policy", "rabin_karp: window history policy",
 *          "rabin_karp: position capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rabin_karp(const char* text, size_t text_len,
                                                                 const char* pattern, size_t pattern_len,
                                                                 const datamunge_algorithms_RabinKarpOptions* options,
                                                                 bool capture,
                                                                 datamunge_algorithms_RabinKarpResult* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_RabinKarpResult_free(datamunge_algorithms_RabinKarpResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RABIN_KARP_H */
