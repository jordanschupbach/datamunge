/** @file md5.h
 *  @brief RFC 1321 MD5: digests, incremental hashing, compression traces and avalanche studies.
 *
 *  MD5 is a fixed checksum, not a collision-resistant security primitive (RFC 6151); do not use
 *  it for adversarial integrity or authentication.
 *
 *  C++: datamunge/algorithms/md5.hpp wraps this API (datamunge::algorithms::md5 and friends).
 *
 *  Reference: Rivest (1992), RFC 1321, The MD5 Message-Digest Algorithm.
 */
#ifndef DATAMUNGE_ALGORITHMS_MD5_H
#define DATAMUNGE_ALGORITHMS_MD5_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Digest size in bytes. */
#define DATAMUNGE_MD5_DIGEST_SIZE 16
/** @brief Lowercase hexadecimal digest length, excluding the terminator. */
#define DATAMUNGE_MD5_HEX_SIZE 32

/** @brief Digest and padding/block/step accounting from one run of the compression function. */
typedef struct datamunge_algorithms_MD5Analysis {
  uint8_t digest[DATAMUNGE_MD5_DIGEST_SIZE]; /**< Digest bytes in RFC output order. */
  size_t input_bytes;                         /**< Original message bytes. */
  size_t padded_bytes;                        /**< Padded message bytes, a positive multiple of 64. */
  uint64_t encoded_bit_length;                /**< Input bytes times 8, modulo 2^64. */
  size_t blocks;                              /**< Compression blocks. */
  size_t steps;                               /**< Compression steps, 64 per block. */
} datamunge_algorithms_MD5Analysis;

/** @brief One modulo-2^32 compression step (state in a, b, c, d order). */
typedef struct datamunge_algorithms_MD5Step {
  size_t block;       /**< Zero-based compression block. */
  size_t index;       /**< Zero-based step within the block. */
  uint32_t before[4]; /**< a, b, c, d before the step. */
  uint32_t function;  /**< Round Boolean function value. */
  size_t word_index;  /**< Selected message word, 0..15. */
  uint32_t word;      /**< Decoded message word. */
  uint32_t constant;  /**< RFC additive constant. */
  unsigned shift;     /**< Left rotation amount. */
  uint32_t sum;       /**< Modular input to the rotation. */
  uint32_t rotated;   /**< Rotated word. */
  uint32_t after[4];  /**< a, b, c, d after the step. */
} datamunge_algorithms_MD5Step;

/** @brief One decoded block and its feed-forward (chain in A, B, C, D order). */
typedef struct datamunge_algorithms_MD5Block {
  size_t offset;             /**< Byte offset in the padded message. */
  uint32_t words[16];        /**< Little-endian message words. */
  uint32_t before[4];        /**< Incoming chaining state. */
  uint32_t working_after[4]; /**< Working a, b, c, d after the 64 steps. */
  uint32_t after[4];         /**< Chaining state after the modular feed-forward. */
} datamunge_algorithms_MD5Block;

/** @brief Complete history of one hash. Release the members with datamunge_algorithms_MD5Trace_free(). */
typedef struct datamunge_algorithms_MD5Trace {
  char* input;                           /**< Copy of the original bytes (NUL-terminated for convenience). */
  size_t input_size;                     /**< Original byte count. */
  char* padded;                          /**< The padded message. */
  size_t padded_size;                    /**< Padded byte count. */
  datamunge_algorithms_MD5Analysis analysis; /**< Digest and work of the same run. */
  datamunge_algorithms_MD5Step* steps;  /**< Every step in order (blocks * 64). */
  size_t step_count;                     /**< Number of steps. */
  datamunge_algorithms_MD5Block* blocks; /**< Every block in order. */
  size_t block_count;                    /**< Number of blocks. */
  size_t captured_entries;               /**< Logical capture count N + 2P + B + 16. */
} datamunge_algorithms_MD5Trace;

/** @brief One single-bit input mutation and the digest bits it changed. */
typedef struct datamunge_algorithms_MD5Flip {
  size_t bit;       /**< Flipped input bit (byte-major, least-significant bit first). */
  unsigned changed; /**< Hamming distance to the baseline digest, 0..128. */
} datamunge_algorithms_MD5Flip;

/** @brief Every single-bit mutation of a message. Release with datamunge_algorithms_MD5Avalanche_free(). */
typedef struct datamunge_algorithms_MD5Avalanche {
  uint8_t baseline[DATAMUNGE_MD5_DIGEST_SIZE]; /**< Digest of the unmodified message. */
  datamunge_algorithms_MD5Flip* flips;         /**< One outcome per input bit. */
  size_t flip_count;                            /**< 8 * message bytes. */
  double mean_changed;                          /**< Mean changed bits (0 when there are no flips). */
  unsigned minimum_changed;                     /**< Minimum changed bits (0 when there are no flips). */
  unsigned maximum_changed;                     /**< Maximum changed bits (0 when there are no flips). */
} datamunge_algorithms_MD5Avalanche;

/** @brief Incremental hashing state. Initialise with datamunge_algorithms_MD5Context_init(). */
typedef struct datamunge_algorithms_MD5Context {
  uint32_t chain[4];      /**< Chaining state. */
  unsigned char block[64]; /**< Bytes not yet compressed. */
  size_t buffered;        /**< Valid bytes in `block`. */
  uint64_t total;         /**< Bytes hashed so far, modulo 2^64. */
} datamunge_algorithms_MD5Context;

/** @brief Digest of @p message.
 *  @param message Arbitrary bytes (embedded NUL allowed).
 *  @param digest Receives 16 bytes in RFC output order.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR if the padded size is not representable. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5(datamunge_text message, uint8_t digest[DATAMUNGE_MD5_DIGEST_SIZE]);

/** @brief Digest of @p message as 32 lowercase hexadecimal characters.
 *  @param message Arbitrary bytes.
 *  @param hex Receives the digits and a terminating NUL (33 bytes).
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5_hex(datamunge_text message, char hex[DATAMUNGE_MD5_HEX_SIZE + 1]);

/** @brief Writes 16 digest bytes as 32 lowercase hexadecimal characters plus NUL.
 *  @param digest The digest.
 *  @param hex Receives 33 bytes. */
DATAMUNGE_C_API void datamunge_algorithms_md5_digest_hex(const uint8_t digest[DATAMUNGE_MD5_DIGEST_SIZE],
                                                         char hex[DATAMUNGE_MD5_HEX_SIZE + 1]);

/** @brief Starts an incremental hash (constant memory; for files and streams).
 *  @param context The state to initialise. */
DATAMUNGE_C_API void datamunge_algorithms_MD5Context_init(datamunge_algorithms_MD5Context* context);

/** @brief Hashes @p size more bytes.
 *  @param context An initialised state.
 *  @param data The bytes (may be NULL when @p size is 0).
 *  @param size Number of bytes. */
DATAMUNGE_C_API void datamunge_algorithms_MD5Context_update(datamunge_algorithms_MD5Context* context, const void* data,
                                                     size_t size);

/** @brief Finishes an incremental hash; the same digest as datamunge_algorithms_md5() on all
 *         bytes passed to update. The context must be re-initialised before reuse.
 *  @param context The state.
 *  @param digest Receives 16 bytes. */
DATAMUNGE_C_API void datamunge_algorithms_MD5Context_final(datamunge_algorithms_MD5Context* context,
                                                    uint8_t digest[DATAMUNGE_MD5_DIGEST_SIZE]);

/** @brief Digest and same-run padding/block/step accounting.
 *  @param message Arbitrary bytes.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5_analyze(datamunge_text message,
                                                                  datamunge_algorithms_MD5Analysis* out);

/** @brief Captures every decoded block, step and feed-forward.
 *
 *  The complete logical quota N + 2P + B + 16 (N input bytes, P padded bytes, B blocks) is
 *  checked against @p max_entries before anything is copied.
 *  @param message Arbitrary bytes.
 *  @param max_entries Cap on the logical quota; 0 disables it (the C++ default is 1000000).
 *  @param out Receives the trace; release with datamunge_algorithms_MD5Trace_free(). Zeroed on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR (geometry or quota) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5_trace(datamunge_text message, size_t max_entries,
                                                                datamunge_algorithms_MD5Trace* out);

/** @brief Releases a trace's members and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MD5Trace_free(datamunge_algorithms_MD5Trace* trace);

/** @brief Differing bits between two digests.
 *  @param a First digest.
 *  @param b Second digest.
 *  @return 0..128. */
DATAMUNGE_C_API unsigned datamunge_algorithms_md5_hamming(const uint8_t a[DATAMUNGE_MD5_DIGEST_SIZE],
                                                          const uint8_t b[DATAMUNGE_MD5_DIGEST_SIZE]);

/** @brief Differing bits between two a, b, c, d working states.
 *  @param a First state.
 *  @param b Second state.
 *  @return 0..128. */
DATAMUNGE_C_API unsigned datamunge_algorithms_md5_state_hamming(const uint32_t a[4], const uint32_t b[4]);

/** @brief Hashes every single-bit mutation of @p message (8N mutants, O(N^2) time).
 *  @param message Baseline bytes.
 *  @param max_flips Cap on 8N, checked before hashing; 0 disables it (the C++ default is 1000000).
 *  @param out Receives the study; release with datamunge_algorithms_MD5Avalanche_free(). Zeroed on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR (geometry or cap) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5_avalanche(datamunge_text message, size_t max_flips,
                                                                    datamunge_algorithms_MD5Avalanche* out);

/** @brief Releases a study's members and zeroes it (NULL is ignored).
 *  @param avalanche The study. */
DATAMUNGE_C_API void datamunge_algorithms_MD5Avalanche_free(datamunge_algorithms_MD5Avalanche* avalanche);

/** @brief The nine-byte avalanche fixture, "avalanche" (72 single-bit flips).
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_md5_demo_message(void);

/** @brief Number of RFC 1321 reference vectors (7). */
DATAMUNGE_C_API size_t datamunge_algorithms_md5_reference_vector_count(void);

/** @brief One published RFC 1321 test message and its expected hexadecimal digest.
 *  @param index 0 .. count - 1, in RFC order.
 *  @param message Receives the static message.
 *  @param digest_hex Receives the static expected digest.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_md5_reference_vector(size_t index, const char** message,
                                                                           const char** digest_hex);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MD5_H */
