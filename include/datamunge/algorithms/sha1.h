/** @file sha1.h
 *  @brief FIPS 180-4 SHA-1 digests with optional schedules, working rounds and avalanche studies.
 *
 *  SHA-1 is broken for collision resistance (SHAttered, 2017); use it only for legacy
 *  compatibility and study.
 *
 *  C++: datamunge/algorithms/sha1.hpp wraps this API (datamunge::algorithms::sha1, sha1_hex,
 *  sha1_run, sha1_trace, sha1_avalanche).
 *
 *  Reference: NIST FIPS 180-4 (2015), Secure Hash Standard, doi:10.6028/NIST.FIPS.180-4.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHA1_H
#define DATAMUNGE_ALGORITHMS_SHA1_H

#include <datamunge/algorithms/sha_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Digest size in bytes. */
#define DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE 20

/** @brief One working round. */
typedef struct datamunge_algorithms_SHA1Round {
  size_t index;       /**< Round within its block (0..79). */
  uint32_t word;      /**< Scheduled word consumed. */
  uint32_t before[5]; /**< a..e before the round. */
  uint32_t after[5];  /**< a..e after the round. */
} datamunge_algorithms_SHA1Round;

/** @brief One compression block with all 80 rounds. */
typedef struct datamunge_algorithms_SHA1Block {
  size_t offset;                          /**< Byte offset in the padded message. */
  uint32_t schedule[80];                  /**< Expanded schedule. */
  uint32_t before[5];                     /**< Incoming chaining words. */
  uint32_t after[5];                      /**< Chaining words after feed-forward. */
  datamunge_algorithms_SHA1Round rounds[80]; /**< Working rounds in order. */
} datamunge_algorithms_SHA1Block;

/** @brief Digest, work and optional blocks. Release with datamunge_algorithms_SHA1Run_free(). */
typedef struct datamunge_algorithms_SHA1Run {
  uint8_t digest[DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE]; /**< Big-endian digest. */
  size_t message_bytes;       /**< Original byte count. */
  size_t padded_bytes;        /**< Padded byte count. */
  size_t compression_blocks;  /**< Processed blocks. */
  size_t schedule_expansions; /**< Words generated beyond the first sixteen per block. */
  size_t rounds;              /**< Executed rounds. */
  datamunge_algorithms_SHA1Block* blocks; /**< Captured blocks (trace only). */
  size_t block_count;         /**< Number of captured blocks. */
} datamunge_algorithms_SHA1Run;

/** @brief Digest and work of @p size bytes at @p message (no records).
 *  @param options NULL for the defaults (1000000 bytes, 1000000 trace entries).
 *  @return DATAMUNGE_LENGTH_ERROR when the length, padding or a policy is exceeded. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha1_run(const char* message, size_t size,
                                                               const datamunge_algorithms_SHAOptions* options,
                                                               datamunge_algorithms_SHA1Run* out);

/** @brief As datamunge_algorithms_sha1_run() with every block and round (1051 entries per block). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha1_trace(const char* message, size_t size,
                                                                 const datamunge_algorithms_SHAOptions* options,
                                                                 datamunge_algorithms_SHA1Run* out);

/** @brief Releases the captured blocks of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_SHA1Run_free(datamunge_algorithms_SHA1Run* run);

/** @brief Raw digest without a byte policy.
 *  @return DATAMUNGE_LENGTH_ERROR only beyond the FIPS length capacity. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha1(const char* message, size_t size,
                                                           uint8_t out[DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE]);

/** @brief Lowercase hexadecimal digest written to @p out (40 characters plus NUL). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha1_hex(const char* message, size_t size, char out[41]);

/** @brief Digest change for every single input-bit flip (LSB first).
 *  @param max_flips Flip policy; zero disables.
 *  @p out is overwritten; release it with datamunge_algorithms_HashAvalanche_free().
 *  @return DATAMUNGE_LENGTH_ERROR when a flip, byte or count bound is exceeded, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sha1_avalanche(const char* message, size_t size,
                                                                     size_t max_flips,
                                                                     const datamunge_algorithms_SHAOptions* options,
                                                                     datamunge_algorithms_HashAvalanche* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHA1_H */
