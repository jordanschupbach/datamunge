/** @file sha256.h
 *  @brief FIPS 180-4 SHA-256 digests with optional schedules, working rounds, streamed input and
 *         avalanche studies.
 *
 *  C++: datamunge/algorithms/sha256.hpp wraps this API (datamunge::algorithms::sha256, sha256_hex,
 *  sha256_run, sha256_trace, sha256_stream_hex, sha256_avalanche).
 *
 *  Reference: NIST FIPS 180-4 (2015), Secure Hash Standard, doi:10.6028/NIST.FIPS.180-4.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHA256_H
#define DATAMUNGE_ALGORITHMS_SHA256_H

#include <datamunge/algorithms/sha_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Digest size in bytes. */
#define DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE 32

/** @brief One working round. */
typedef struct datamunge_algorithms_SHA256Round {
  size_t index;       /**< Round within its block (0..63). */
  uint32_t word;      /**< Scheduled word consumed. */
  uint32_t before[8]; /**< a..h before the round. */
  uint32_t after[8];  /**< a..h after the round. */
} datamunge_algorithms_SHA256Round;

/** @brief One compression block with all 64 rounds. */
typedef struct datamunge_algorithms_SHA256Block {
  size_t offset;                            /**< Byte offset in the padded message. */
  uint32_t schedule[64];                    /**< Expanded schedule. */
  uint32_t before[8];                       /**< Incoming chaining words. */
  uint32_t after[8];                        /**< Chaining words after feed-forward. */
  datamunge_algorithms_SHA256Round rounds[64]; /**< Working rounds in order. */
} datamunge_algorithms_SHA256Block;

/** @brief Digest, work and optional blocks. Release with datamunge_algorithms_SHA256Run_free(). */
typedef struct datamunge_algorithms_SHA256Run {
  uint8_t digest[DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE]; /**< Big-endian digest. */
  size_t message_bytes;       /**< Original byte count. */
  size_t padded_bytes;        /**< Padded byte count. */
  size_t compression_blocks;  /**< Processed blocks. */
  size_t schedule_expansions; /**< Words generated beyond the first sixteen per block. */
  size_t rounds;              /**< Executed rounds. */
  datamunge_algorithms_SHA256Block* blocks; /**< Captured blocks (trace only). */
  size_t block_count;         /**< Number of captured blocks. */
} datamunge_algorithms_SHA256Run;

/** @brief Block reader for streamed input: fill @p buffer with the @p count bytes at @p offset.
 *  Offsets are visited once, in increasing order. Return DATAMUNGE_OK or an error status. */
typedef datamunge_status (*datamunge_algorithms_SHA256Read)(void* user, size_t offset, char* buffer, size_t count);

/** @brief Digest and work of @p size bytes at @p message (no records).
 *  @param options NULL for the defaults (1000000 bytes, 1000000 trace entries).
 *  @return DATAMUNGE_LENGTH_ERROR when the length, padding or a policy is exceeded. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256_run(const char* message, size_t size,
                                                                 const datamunge_algorithms_SHAOptions* options,
                                                                 datamunge_algorithms_SHA256Run* out);

/** @brief As datamunge_algorithms_sha256_run() with every block and round (1233 entries per block). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256_trace(const char* message, size_t size,
                                                                   const datamunge_algorithms_SHAOptions* options,
                                                                   datamunge_algorithms_SHA256Run* out);

/** @brief Releases the captured blocks of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_SHA256Run_free(datamunge_algorithms_SHA256Run* run);

/** @brief Raw digest without a byte policy.
 *  @return DATAMUNGE_LENGTH_ERROR only beyond the FIPS length capacity. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256(const char* message, size_t size,
                                                             uint8_t out[DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE]);

/** @brief Lowercase hexadecimal digest written to @p out (64 characters plus NUL). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256_hex(const char* message, size_t size, char out[65]);

/** @brief Hex digest of @p bytes bytes supplied block by block through @p read (constant storage).
 *  @return DATAMUNGE_LENGTH_ERROR beyond the FIPS length capacity, or the reader's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256_stream_hex(size_t bytes,
                                                                        datamunge_algorithms_SHA256Read read,
                                                                        void* user, char out[65]);

/** @brief Digest change for every single input-bit flip (LSB first).
 *  @param max_flips Flip policy; zero disables.
 *  @p out is overwritten; release it with datamunge_algorithms_HashAvalanche_free().
 *  @return DATAMUNGE_LENGTH_ERROR when a flip, byte or count bound is exceeded, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha256_avalanche(const char* message, size_t size,
                                                                       size_t max_flips,
                                                                       const datamunge_algorithms_SHAOptions* options,
                                                                       datamunge_algorithms_HashAvalanche* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHA256_H */
