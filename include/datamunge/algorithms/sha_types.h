/** @file sha_types.h
 *  @brief Shared checked digest geometry and full-support avalanche summaries.
 *
 *  C++: datamunge/algorithms/sha_types.hpp (SHAOptions, HashAvalanche) holds the same fields;
 *  the C ports of sha1/sha256 use these records.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHA_TYPES_H
#define DATAMUNGE_ALGORITHMS_SHA_TYPES_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Complete message and optional native history bounds; zero disables a size policy. */
typedef struct datamunge_algorithms_SHAOptions {
  size_t max_bytes;         /**< Complete original raw message-byte cap (default 1000000). */
  size_t max_trace_entries; /**< Captured schedule words, chain words and round records (default 1000000). */
} datamunge_algorithms_SHAOptions;

/** @brief The default options (both caps 1000000), like C++ `SHAOptions{}`.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SHAOptions datamunge_algorithms_SHAOptions_default(void) {
  datamunge_algorithms_SHAOptions o;
  o.max_bytes = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Single-input-bit hash sensitivity summary. Arrays and the hex string are
 *  library-allocated; release them with datamunge_algorithms_HashAvalanche_free(). */
typedef struct datamunge_algorithms_HashAvalanche {
  char* baseline_hex;        /**< Unmodified-message digest in lowercase hex (NUL-terminated). */
  size_t* changed_bits;      /**< Digest Hamming distance for each LSB-first input bit flip. */
  size_t changed_bits_size;  /**< Number of flips. */
  size_t* histogram;         /**< Full support 0..digest_bits. */
  size_t histogram_size;     /**< digest_bits + 1. */
  double mean;               /**< Mean changed bits, zero when there are no flips. */
  size_t hash_calls;         /**< Baseline plus one call per input bit. */
  size_t compression_blocks; /**< Total compression blocks across all calls. */
} datamunge_algorithms_HashAvalanche;

/** @brief Releases a summary's arrays and zeroes it (NULL is accepted).
 *  @param a The summary. */
DATAMUNGE_C_INLINE void datamunge_algorithms_HashAvalanche_free(datamunge_algorithms_HashAvalanche* a) {
  if (!a) return;
  datamunge_free(a->baseline_hex);
  datamunge_free(a->changed_bits);
  datamunge_free(a->histogram);
  a->baseline_hex = NULL;
  a->changed_bits = NULL;
  a->histogram = NULL;
  a->changed_bits_size = 0;
  a->histogram_size = 0;
  a->mean = 0.0;
  a->hash_calls = 0;
  a->compression_blocks = 0;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHA_TYPES_H */
