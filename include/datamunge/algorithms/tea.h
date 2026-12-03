/** @file tea.h
 *  @brief Tiny Encryption Algorithm (TEA): 32 cycles of two dependent Feistel half updates on a
 *         64-bit block (two 32-bit words) under a 128-bit key (four words), modulo 2^32, with an
 *         optional per-cycle record. No byte serialization is implied.
 *
 *  All functions are infallible and allocation-free (the record lives in the run).
 *
 *  C++: datamunge/algorithms/tea.hpp wraps this API (datamunge::algorithms::tea_encrypt_run,
 *  tea_encrypt_trace, tea_encrypt, tea_decrypt_run, tea_decrypt_trace, tea_decrypt).
 *
 *  Reference: Wheeler and Needham (1994), TEA, a Tiny Encryption Algorithm, FSE 1994, LNCS 1008.
 */
#ifndef DATAMUNGE_ALGORITHMS_TEA_H
#define DATAMUNGE_ALGORITHMS_TEA_H

#include <datamunge/base/export.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One cycle. */
typedef struct datamunge_algorithms_TEAStep {
  uint32_t cycle;         /**< Cycle 1..32. */
  uint32_t sum;           /**< Schedule word used (decryption records it before the decrement). */
  uint32_t before[2];     /**< Words before the cycle. */
  uint32_t first_updated; /**< First modified half (left encrypting, right decrypting). */
  uint32_t after[2];      /**< Words after the cycle. */
} datamunge_algorithms_TEAStep;

/** @brief Block, counters and record. */
typedef struct datamunge_algorithms_TEARun {
  uint32_t value[2];     /**< Final block. */
  bool decrypting;       /**< Inverse schedule used. */
  uint32_t cycles;       /**< Always 32. */
  uint32_t half_updates; /**< Always 64. */
  datamunge_algorithms_TEAStep steps[32]; /**< Cycles (trace only). */
  size_t step_count;     /**< 32 when traced, else 0. */
} datamunge_algorithms_TEARun;

/** @brief Encrypts @p v under @p k. */
DATAMUNGE_C_API void datamunge_algorithms_tea_encrypt_run(const uint32_t v[2], const uint32_t k[4],
                                                          datamunge_algorithms_TEARun* out);
/** @brief As datamunge_algorithms_tea_encrypt_run(), recording every cycle. */
DATAMUNGE_C_API void datamunge_algorithms_tea_encrypt_trace(const uint32_t v[2], const uint32_t k[4],
                                                            datamunge_algorithms_TEARun* out);
/** @brief Encrypts @p v under @p k into @p out (may alias @p v). */
DATAMUNGE_C_API void datamunge_algorithms_tea_encrypt(const uint32_t v[2], const uint32_t k[4], uint32_t out[2]);
/** @brief Decrypts @p v under @p k. */
DATAMUNGE_C_API void datamunge_algorithms_tea_decrypt_run(const uint32_t v[2], const uint32_t k[4],
                                                          datamunge_algorithms_TEARun* out);
/** @brief As datamunge_algorithms_tea_decrypt_run(), recording every cycle. */
DATAMUNGE_C_API void datamunge_algorithms_tea_decrypt_trace(const uint32_t v[2], const uint32_t k[4],
                                                            datamunge_algorithms_TEARun* out);
/** @brief Decrypts @p v under @p k into @p out (may alias @p v). */
DATAMUNGE_C_API void datamunge_algorithms_tea_decrypt(const uint32_t v[2], const uint32_t k[4], uint32_t out[2]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TEA_H */
