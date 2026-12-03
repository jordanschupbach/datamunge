/** @file fnv_hash.h
 *  @brief FNV-1a 32- and 64-bit integer hashes and a trace of their byte updates.
 *
 *  Non-cryptographic fixed-width arithmetic: h = basis; for each byte, h = (h ^ byte) * prime
 *  modulo 2^bits. No text normalization or terminator.
 *
 *  C++: datamunge/algorithms/fnv_hash.hpp wraps this API.
 *
 *  Reference: Fowler, Noll and Vo; RFC 9923, The FNV Non-Cryptographic Hash Algorithm.
 */
#ifndef DATAMUNGE_ALGORITHMS_FNV_HASH_H
#define DATAMUNGE_ALGORITHMS_FNV_HASH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One consumed byte. */
typedef struct datamunge_algorithms_FNVStep {
  size_t index;    /**< Byte position. */
  unsigned byte;   /**< Input byte, 0..255. */
  uint64_t before; /**< Accumulator before XOR (zero-extended for 32 bits). */
  uint64_t xored;  /**< XOR result before multiplication. */
  uint64_t after;  /**< Accumulator after multiplication modulo 2^bits. */
} datamunge_algorithms_FNVStep;

/** @brief Hash value and one record per byte. Release with datamunge_algorithms_FNVTrace_free(). */
typedef struct datamunge_algorithms_FNVTrace {
  unsigned bits;                       /**< 32 or 64. */
  uint64_t value;                      /**< Final hash. */
  datamunge_algorithms_FNVStep* steps; /**< Records (library-allocated). */
  size_t step_count;                   /**< Number of records. */
} datamunge_algorithms_FNVTrace;

/** @brief Releases the steps of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FNVTrace_free(datamunge_algorithms_FNVTrace* trace);

/** @brief 64-bit FNV-1a of @p data. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_fnv1a_64(datamunge_text data);
/** @brief 32-bit FNV-1a of @p data. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_fnv1a_32(datamunge_text data);

/** @brief Hashes and records every byte update (max_records 0 disables the quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT if bits is not 32 or 64; DATAMUNGE_LENGTH_ERROR over the quota;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fnv1a_trace(datamunge_text data, unsigned bits,
                                                                  size_t max_records,
                                                                  datamunge_algorithms_FNVTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FNV_HASH_H */
