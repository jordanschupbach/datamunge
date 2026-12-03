/** @file siphash.h
 *  @brief SipHash-2-4 with optional SipRound capture, fixtures and bucket-count studies.
 *
 *  C++: datamunge/algorithms/siphash.hpp wraps this API (siphash24, siphash24_trace, ...).
 *
 *  Reference: Aumasson and Bernstein (2012), SipHash: a fast short-input PRF.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIPHASH_H
#define DATAMUNGE_ALGORITHMS_SIPHASH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Message and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SipHashOptions {
  size_t max_bytes;         /**< Complete message-byte cap (default 1000000). */
  size_t max_round_records; /**< Captured SipRound records cap (default 1000000). */
} datamunge_algorithms_SipHashOptions;

/** @brief One SipRound with the four words before and after. */
typedef struct datamunge_algorithms_SipHashRound {
  size_t block;       /**< Absorbed block index, tail included. */
  bool finalization;  /**< Four-round finalization after v2 ^= 0xff. */
  size_t round;       /**< Zero-based round within compression or finalization. */
  uint64_t before[4]; /**< Words before this SipRound. */
  uint64_t after[4];  /**< Words after this SipRound. */
} datamunge_algorithms_SipHashRound;

/** @brief Hash, work counters and optional history. Release with datamunge_algorithms_SipHashRun_free(). */
typedef struct datamunge_algorithms_SipHashRun {
  uint64_t hash;                              /**< XOR of the four final words. */
  size_t blocks;                              /**< Eight-byte blocks plus the tail/length block. */
  size_t rounds;                              /**< Executed SipRounds, 2*blocks+4. */
  datamunge_algorithms_SipHashRound* history; /**< Round records (trace only), else NULL. */
  size_t history_size;                        /**< Number of records. */
} datamunge_algorithms_SipHashRun;

/** @brief Default options (both caps 1000000).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SipHashOptions datamunge_algorithms_SipHashOptions_default(void) {
  datamunge_algorithms_SipHashOptions o;
  o.max_bytes = 1000000;
  o.max_round_records = 1000000;
  return o;
}

/** @brief SipHash-2-4 of a message, optionally capturing every SipRound.
 *  @param key 16 key bytes.
 *  @param message Raw bytes.
 *  @param options Policies.
 *  @param capture Nonzero to record the rounds.
 *  @param out Receives the run; release with datamunge_algorithms_SipHashRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR for a policy; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_siphash24_run(const uint8_t key[16], datamunge_text message,
                                                                    datamunge_algorithms_SipHashOptions options, int capture,
                                                                    datamunge_algorithms_SipHashRun* out);

/** @brief Releases a run's history (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SipHashRun_free(datamunge_algorithms_SipHashRun* run);

/** @brief SipHash-2-4 without a size cap.
 *  @param key 16 key bytes.
 *  @param message Raw bytes.
 *  @return The 64-bit hash. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_siphash24(const uint8_t key[16], datamunge_text message);

/** @brief The reference key 00 01 ... 0f.
 *  @param key Receives 16 bytes. */
DATAMUNGE_C_API void datamunge_algorithms_siphash_example_key(uint8_t key[16]);

/** @brief The reference message of bytes 0, 1, ..., (n-1) mod 256.
 *  @param n Length, at most 1000000.
 *  @param out Caller buffer of n bytes.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR for n > 1000000. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_siphash_example_message(size_t n, char* out);

/** @brief Number of fixture words (32).
 *  @return The count. */
DATAMUNGE_C_API size_t datamunge_algorithms_siphash_example_word_count(void);

/** @brief One fixture word.
 *  @param i Index below datamunge_algorithms_siphash_example_word_count().
 *  @return A static NUL-terminated word, or NULL when out of range. */
DATAMUNGE_C_API const char* datamunge_algorithms_siphash_example_word(size_t i);

/** @brief Counts messages per bucket hash % buckets.
 *  @param key 16 key bytes.
 *  @param messages Message views (may be NULL only on the error paths).
 *  @param count Number of messages, at most 1000000.
 *  @param buckets Positive bucket count, at most 1000000.
 *  @param counts Caller buffer of buckets entries.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for zero buckets; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_siphash_bucket_counts(const uint8_t key[16],
                                                                            const datamunge_text* messages, size_t count,
                                                                            size_t buckets, size_t* counts);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIPHASH_H */
