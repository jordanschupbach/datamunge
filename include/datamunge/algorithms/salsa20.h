/** @file salsa20.h
 *  @brief Salsa20/20 core, block function, checked XOR streams, traces and byte studies.
 *
 *  C++: datamunge/algorithms/salsa20.hpp wraps this API (salsa20_core, salsa20_block, ...).
 *
 *  Reference: Bernstein (2005), Salsa20 specification.
 */
#ifndef DATAMUNGE_ALGORITHMS_SALSA20_H
#define DATAMUNGE_ALGORITHMS_SALSA20_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One quarter-round: round, quartet, word indices and words before/after. */
typedef struct datamunge_algorithms_Salsa20Quarter {
  size_t round;       /**< Round 0..19 (even column, odd row). */
  size_t quarter;     /**< Quartet 0..3. */
  size_t indices[4];  /**< State word indices in a, b, c, d order. */
  uint32_t before[4]; /**< Words before the four ARX updates. */
  uint32_t after[4];  /**< Words after those updates. */
} datamunge_algorithms_Salsa20Quarter;

/** @brief Full history of one core call. */
typedef struct datamunge_algorithms_Salsa20CoreTrace {
  uint32_t initial[16];                            /**< Little-endian input words. */
  uint32_t mixed[16];                              /**< State after 20 rounds, before feed-forward. */
  uint32_t output_words[16];                       /**< Modulo 2^32 sums of mixed and initial words. */
  uint8_t bytes[64];                               /**< Emitted core output. */
  datamunge_algorithms_Salsa20Quarter quarters[80]; /**< The 80 quarter-round records. */
} datamunge_algorithms_Salsa20CoreTrace;

/** @brief Stream size policies; zero disables a cap. */
typedef struct datamunge_algorithms_Salsa20Options {
  size_t max_bytes;         /**< Complete input/output byte count (default 1000000). */
  size_t max_trace_entries; /**< 65 entries per captured block (default 1000000). */
} datamunge_algorithms_Salsa20Options;

/** @brief One used keystream block of a traced stream. */
typedef struct datamunge_algorithms_Salsa20BlockRecord {
  uint64_t counter;      /**< Block counter. */
  size_t offset;         /**< First message byte using this block. */
  size_t used;           /**< XOR byte count, 1..64. */
  uint8_t keystream[64]; /**< The generated block. */
} datamunge_algorithms_Salsa20BlockRecord;

/** @brief XOR output and work of one stream. Release with datamunge_algorithms_Salsa20StreamRun_free(). */
typedef struct datamunge_algorithms_Salsa20StreamRun {
  char* output;                                   /**< XOR output (output_size bytes plus a NUL). */
  size_t output_size;                             /**< Byte count. */
  size_t block_calls;                             /**< Generated counter blocks. */
  size_t byte_xors;                               /**< Message-byte XOR updates. */
  datamunge_algorithms_Salsa20BlockRecord* blocks; /**< Block records (trace only), else NULL. */
  size_t blocks_size;                             /**< Number of block records. */
} datamunge_algorithms_Salsa20StreamRun;

/** @brief Byte-value counts over consecutive keystream blocks. */
typedef struct datamunge_algorithms_Salsa20ByteStudy {
  size_t counts[256]; /**< Individual byte values. */
  size_t groups[16];  /**< High-nibble bins. */
  size_t blocks;      /**< Generated blocks. */
  size_t bytes;       /**< Observed bytes, 64 * blocks. */
} datamunge_algorithms_Salsa20ByteStudy;

/** @brief Default options (both caps 1000000).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_Salsa20Options datamunge_algorithms_Salsa20Options_default(void) {
  datamunge_algorithms_Salsa20Options o;
  o.max_bytes = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief The Salsa20/20 core (hash) of a 64-byte input.
 *  @param in 64 input bytes.
 *  @param out 64 output bytes. */
DATAMUNGE_C_API void datamunge_algorithms_salsa20_core(const uint8_t in[64], uint8_t out[64]);

/** @brief Traced core call.
 *  @param in 64 input bytes.
 *  @param max_trace_entries Capture cap (768 entries needed); zero disables it.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR when 0 < cap < 768. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_salsa20_core_trace(const uint8_t in[64], size_t max_trace_entries,
                                                                         datamunge_algorithms_Salsa20CoreTrace* out);

/** @brief One keystream block for key, counter and nonce.
 *  @param key 32 key bytes.
 *  @param counter Block counter.
 *  @param nonce 8 nonce bytes.
 *  @param out 64 output bytes. */
DATAMUNGE_C_API void datamunge_algorithms_salsa20_block(const uint8_t key[32], uint64_t counter, const uint8_t nonce[8],
                                                        uint8_t out[64]);

/** @brief XORs data with the keystream starting at counter.
 *  @param key 32 key bytes.
 *  @param counter First block counter.
 *  @param nonce 8 nonce bytes.
 *  @param data Message bytes.
 *  @param options Size policies.
 *  @param capture Nonzero to record every used block.
 *  @param out Receives the run; release with datamunge_algorithms_Salsa20StreamRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR for a size policy; DATAMUNGE_OVERFLOW when the
 *          last counter would exceed 2^64-1; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_salsa20_stream(const uint8_t key[32], uint64_t counter,
                                                                     const uint8_t nonce[8], datamunge_text data,
                                                                     datamunge_algorithms_Salsa20Options options, int capture,
                                                                     datamunge_algorithms_Salsa20StreamRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_Salsa20StreamRun_free(datamunge_algorithms_Salsa20StreamRun* run);

/** @brief Counts byte values over blocks consecutive keystream blocks.
 *  @param key 32 key bytes.
 *  @param nonce 8 nonce bytes.
 *  @param counter First block counter.
 *  @param blocks Block count.
 *  @param max_bytes Cap on 64 * blocks; zero disables it.
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_salsa20_byte_study(const uint8_t key[32], const uint8_t nonce[8],
                                                                         uint64_t counter, size_t blocks, size_t max_bytes,
                                                                         datamunge_algorithms_Salsa20ByteStudy* out);

/** @brief Bernstein's documented core example input and output.
 *  @param input Receives the 64 input bytes.
 *  @param expected Receives the 64 expected output bytes. */
DATAMUNGE_C_API void datamunge_algorithms_salsa20_example_core(uint8_t input[64], uint8_t expected[64]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SALSA20_H */
