/** @file hmac.h
 *  @brief HMAC-SHA-256 (RFC 2104 / FIPS 198-1) with input policy, work counts and pad traces.
 *
 *  C++: datamunge/algorithms/hmac.hpp wraps this API (hmac_sha256, hmac_sha256_hex,
 *  hmac_sha256_run, hmac_sha256_trace and hmac_detail helpers).
 *
 *  Reference: H. Krawczyk, M. Bellare and R. Canetti (1997), RFC 2104, HMAC: Keyed-Hashing for
 *  Message Authentication.
 */
#ifndef DATAMUNGE_ALGORITHMS_HMAC_H
#define DATAMUNGE_ALGORITHMS_HMAC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief SHA-256 calls and their input/padding accounting. */
typedef struct datamunge_algorithms_HmacWork {
  size_t sha_calls;     /**< SHA-256 calls. */
  size_t bytes_hashed;  /**< Unpadded bytes hashed. */
  size_t padded_blocks; /**< Padded 64-byte blocks. */
} datamunge_algorithms_HmacWork;

/** @brief Tag and diagnostics of one HMAC. */
typedef struct datamunge_algorithms_HmacRun {
  uint8_t tag[32];                    /**< Final digest. */
  bool key_hashed;                    /**< Whether the key exceeded 64 bytes. */
  size_t key_bytes;                   /**< Key length. */
  size_t message_bytes;               /**< Message length. */
  datamunge_algorithms_HmacWork work; /**< SHA accounting. */
} datamunge_algorithms_HmacRun;

/** @brief Run plus key block, pads and intermediate digests. */
typedef struct datamunge_algorithms_HmacTrace {
  datamunge_algorithms_HmacRun run; /**< Tag and diagnostics. */
  uint8_t key_block[64];            /**< Normalized zero-padded key. */
  uint8_t inner_pad[64];            /**< key_block XOR 0x36. */
  uint8_t outer_pad[64];            /**< key_block XOR 0x5c. */
  uint8_t key_digest[32];           /**< Prehash of an overlong key, else zeros. */
  uint8_t inner_digest[32];         /**< SHA-256(inner_pad || message). */
} datamunge_algorithms_HmacTrace;

/** @brief Checked a + b.  @param a First.  @param b Second.  @param out Receives the sum.
 *  @return DATAMUNGE_LENGTH_ERROR ("HMAC count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_add(size_t a, size_t b, size_t* out);

/** @brief Padded SHA-256 block count of a @p bytes input.
 *  @param bytes Input length.  @param out Receives the block count.
 *  @return DATAMUNGE_LENGTH_ERROR when the length or padded size is unrepresentable. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_blocks(size_t bytes, size_t* out);

/** @brief Validates input sizes against the policy (zero cap disables it) and every count.
 *  @param key_bytes Key length.  @param message_bytes Message length.  @param max_input_bytes Cap.
 *  @return DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_validate(size_t key_bytes, size_t message_bytes,
                                                                    size_t max_input_bytes);

/** @brief One counted SHA-256 call.
 *  @param input Bytes.  @param size Their number.  @param work Counts to update.
 *  @param out Receives the digest.
 *  @return DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_hash(const char* input, size_t size,
                                                                datamunge_algorithms_HmacWork* work, uint8_t out[32]);

/** @brief HMAC-SHA-256 of @p message under @p key.
 *  @param key Key bytes.  @param key_size Their number.  @param message Message bytes.
 *  @param message_size Their number.  @param max_input_bytes Combined input cap; zero disables
 *         (C++ default 1000000).
 *  @param out Receives the run.
 *  @param trace Receives pads and digests when non-NULL (its run member is not written).
 *  @return DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_sha256_run(const char* key, size_t key_size,
                                                                      const char* message, size_t message_size,
                                                                      size_t max_input_bytes,
                                                                      datamunge_algorithms_HmacRun* out,
                                                                      datamunge_algorithms_HmacTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HMAC_H */
