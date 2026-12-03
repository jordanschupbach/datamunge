/** @file chacha20.h
 *  @brief RFC 8439 ChaCha20: quarter round, 64-byte block function and counter-mode XOR,
 *         with optional records of the intermediate values.
 *
 *  C++: datamunge/algorithms/chacha20.hpp wraps this API (datamunge::algorithms::chacha20_quarter_round,
 *  chacha20_quarter_trace, chacha20_block, chacha20_block_trace, chacha20_encrypt, chacha20_encrypt_trace,
 *  chacha20_blocks_required).
 *
 *  Reference: Y. Nir and A. Langley (2018), ChaCha20 and Poly1305 for IETF Protocols, RFC 8439.
 *  This is a teaching implementation; it is not hardened against side channels.
 */
#ifndef DATAMUNGE_ALGORITHMS_CHACHA20_H
#define DATAMUNGE_ALGORITHMS_CHACHA20_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The four words after each add-xor-rotate group of one quarter round. */
typedef struct datamunge_algorithms_ChaChaQuarterTrace {
  uint32_t input[4];     /**< a, b, c, d before. */
  uint32_t stages[4][4]; /**< State after each of the four groups. */
  uint32_t output[4];    /**< a, b, c, d after. */
} datamunge_algorithms_ChaChaQuarterTrace;

/** @brief One quarter round inside the block function. */
typedef struct datamunge_algorithms_ChaChaQuarterStep {
  size_t round;       /**< Round in [0, 19]. */
  size_t indices[4];  /**< State word indices. */
  uint32_t before[4]; /**< Selected words before. */
  uint32_t after[4];  /**< Selected words after. */
} datamunge_algorithms_ChaChaQuarterStep;

/** @brief Intermediate values of one block. */
typedef struct datamunge_algorithms_ChaChaBlockTrace {
  uint32_t initial[16];  /**< Constants, key, counter and nonce words. */
  datamunge_algorithms_ChaChaQuarterStep quarter_rounds[80]; /**< All 80 quarter rounds. */
  uint32_t round_states[20][16]; /**< State after each round. */
  uint32_t feed_forward[16]; /**< Final state plus initial state. */
  uint8_t output[64];    /**< Serialized keystream block. */
} datamunge_algorithms_ChaChaBlockTrace;

/** @brief One keystream block used by the XOR. */
typedef struct datamunge_algorithms_ChaChaXorBlock {
  uint32_t counter;      /**< Block counter. */
  size_t offset;         /**< First message byte. */
  size_t bytes;          /**< Bytes XORed, in [1, 64]. */
  uint8_t keystream[64]; /**< The full block. */
} datamunge_algorithms_ChaChaXorBlock;

/** @brief Encryption output and blocks. Release with datamunge_algorithms_ChaChaEncryptTrace_free(). */
typedef struct datamunge_algorithms_ChaChaEncryptTrace {
  char* output;          /**< Output bytes (library-allocated). */
  size_t output_size;    /**< Number of output bytes (input size). */
  datamunge_algorithms_ChaChaXorBlock* blocks; /**< Blocks in message order. */
  size_t block_count;    /**< Number of blocks. */
} datamunge_algorithms_ChaChaEncryptTrace;

/** @brief Bytes available from @p counter before the 32-bit counter would wrap: (2^32 - counter) * 64.
 *  @param counter Initial block counter.
 *  @return Capacity in bytes. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_chacha20_capacity_bytes(uint32_t counter);

/** @brief Number of blocks needed for @p bytes bytes.
 *  @param counter Initial block counter.
 *  @param bytes Message length.
 *  @param out Receives ceil(bytes / 64).
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR ("ChaCha20: counter range exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chacha20_blocks_required(uint32_t counter, uint64_t bytes,
                                                                               uint64_t* out);

/** @brief Left rotation by @p c modulo 32 bits (only the low five bits of @p c are used).
 *  @param x Word.
 *  @param c Rotation.
 *  @return Rotated word. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_chacha20_rotl(uint32_t x, int c);

/** @brief One quarter round on (a, b, c, d).
 *  @param words Input words.
 *  @param out Receives the output words (may equal @p words). */
DATAMUNGE_C_API void datamunge_algorithms_chacha20_quarter_round(const uint32_t words[4], uint32_t out[4]);

/** @brief One quarter round with its intermediate states.
 *  @param words Input words.
 *  @param out Receives the record. */
DATAMUNGE_C_API void datamunge_algorithms_chacha20_quarter_trace(const uint32_t words[4],
                                                                 datamunge_algorithms_ChaChaQuarterTrace* out);

/** @brief One 64-byte keystream block.
 *  @param key 32-byte key.
 *  @param counter Block counter.
 *  @param nonce 12-byte nonce.
 *  @param out Receives 64 bytes. */
DATAMUNGE_C_API void datamunge_algorithms_chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                                                         uint8_t out[64]);

/** @brief One keystream block with its intermediate values.
 *  @param key 32-byte key.
 *  @param counter Block counter.
 *  @param nonce 12-byte nonce.
 *  @param out Receives the record. */
DATAMUNGE_C_API void datamunge_algorithms_chacha20_block_trace(const uint8_t key[32], uint32_t counter,
                                                               const uint8_t nonce[12],
                                                               datamunge_algorithms_ChaChaBlockTrace* out);

/** @brief XORs @p data with the keystream starting at block @p counter (encryption and decryption).
 *  @param key 32-byte key.
 *  @param counter Initial block counter.
 *  @param nonce 12-byte nonce.
 *  @param data Input bytes.
 *  @param out Receives data.size bytes (caller buffer; may equal data.data).
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR ("ChaCha20: counter range exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chacha20_encrypt(const uint8_t key[32], uint32_t counter,
                                                                       const uint8_t nonce[12], datamunge_text data,
                                                                       char* out);

/** @brief As datamunge_algorithms_chacha20_encrypt(), recording every keystream block.
 *  @param key 32-byte key.
 *  @param counter Initial block counter.
 *  @param nonce 12-byte nonce.
 *  @param data Input bytes.
 *  @param max_blocks Block limit, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("ChaCha20: counter range exhausted", "ChaCha20: block
 *          budget exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chacha20_encrypt_trace(const uint8_t key[32], uint32_t counter,
                                                                             const uint8_t nonce[12], datamunge_text data,
                                                                             size_t max_blocks,
                                                                             datamunge_algorithms_ChaChaEncryptTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ChaChaEncryptTrace_free(datamunge_algorithms_ChaChaEncryptTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHACHA20_H */
