/** @file rc4.h
 *  @brief Historical RC4 KSA/PRGA with permutation decisions and a deterministic bias study.
 *
 *  RC4 has known keystream biases and is prohibited in TLS (RFC 7465); this API is for
 *  historical and conformance study only.
 *
 *  C++: datamunge/algorithms/rc4.hpp wraps this API (Rc4, rc4_keystream, rc4_trace, ...).
 */
#ifndef DATAMUNGE_ALGORITHMS_RC4_H
#define DATAMUNGE_ALGORITHMS_RC4_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One key-scheduling swap decision. */
typedef struct datamunge_algorithms_Rc4KsaStep {
  size_t i;             /**< KSA position 0..255. */
  uint8_t j_before;     /**< Accumulator before this iteration. */
  uint8_t j_after;      /**< Accumulator after adding S[i] and the key byte modulo 256. */
  uint8_t key_byte;     /**< Raw unsigned key byte used. */
  uint8_t left_before;  /**< S[i] before swapping. */
  uint8_t right_before; /**< S[j_after] before swapping. */
} datamunge_algorithms_Rc4KsaStep;

/** @brief One PRGA update, swap and output lookup. */
typedef struct datamunge_algorithms_Rc4Step {
  uint8_t i_before;     /**< Previous i accumulator. */
  uint8_t j_before;     /**< Previous j accumulator. */
  uint8_t i_after;      /**< Incremented i accumulator. */
  uint8_t j_after;      /**< Updated j accumulator. */
  uint8_t left_before;  /**< S[i_after] before the swap. */
  uint8_t right_before; /**< S[j_after] before the swap. */
  uint8_t output_index; /**< Post-swap S[i]+S[j] modulo 256. */
  uint8_t output;       /**< Byte returned from the post-swap permutation. */
} datamunge_algorithms_Rc4Step;

/** @brief Raw RC4 state snapshot. */
typedef struct datamunge_algorithms_Rc4State {
  uint8_t permutation[256]; /**< The permutation. */
  uint8_t i;                /**< PRGA i accumulator. */
  uint8_t j;                /**< PRGA j accumulator. */
} datamunge_algorithms_Rc4State;

/** @brief A live RC4 stream (plain value; copying duplicates the stream). */
typedef struct datamunge_algorithms_Rc4 {
  uint8_t s[256]; /**< KSA/PRGA permutation. */
  uint8_t i;      /**< PRGA i accumulator. */
  uint8_t j;      /**< PRGA j accumulator. */
} datamunge_algorithms_Rc4;

/** @brief Output and history caps; zero disables a cap. */
typedef struct datamunge_algorithms_Rc4Options {
  size_t max_bytes;         /**< Maximum requested output bytes (default 1000000). */
  size_t max_trace_entries; /**< Cap on n + 772 history entries (default 1000000). */
} datamunge_algorithms_Rc4Options;

/** @brief Complete KSA and PRGA history. Release with datamunge_algorithms_Rc4Trace_free(). */
typedef struct datamunge_algorithms_Rc4Trace {
  datamunge_algorithms_Rc4State scheduled;           /**< Post-KSA state before any PRGA byte. */
  datamunge_algorithms_Rc4State final_state;         /**< Post-output state. */
  datamunge_algorithms_Rc4KsaStep scheduling[256];   /**< The 256 KSA decisions. */
  datamunge_algorithms_Rc4Step* steps;               /**< n PRGA records (library-allocated). */
  uint8_t* bytes;                                    /**< n keystream bytes (library-allocated). */
  size_t size;                                       /**< n. */
} datamunge_algorithms_Rc4Trace;

/** @brief Exact second-byte counts over deterministic keys "k<(k*2654435761 mod 2^32) mod 10^6>". */
typedef struct datamunge_algorithms_Rc4BiasStudy {
  size_t counts[256]; /**< Second-byte counts. */
  size_t groups[16];  /**< High-nibble bin counts. */
  size_t keys;        /**< Generated key count. */
  size_t unique_keys; /**< Distinct key strings. */
} datamunge_algorithms_Rc4BiasStudy;

/** @brief Default options (both caps 1000000).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_Rc4Options datamunge_algorithms_Rc4Options_default(void) {
  datamunge_algorithms_Rc4Options o;
  o.max_bytes = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Runs the KSA for a nonempty raw byte key.
 *  @param self The stream to initialize.
 *  @param key Raw key bytes.
 *  @param scheduling NULL, or 256 records receiving the KSA decisions.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an empty key (self is untouched). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_Rc4_init(datamunge_algorithms_Rc4* self, datamunge_text key,
                                                               datamunge_algorithms_Rc4KsaStep* scheduling);

/** @brief Advances one PRGA step and records it.
 *  @param self The stream.
 *  @return The step record. */
DATAMUNGE_C_API datamunge_algorithms_Rc4Step datamunge_algorithms_Rc4_next_step(datamunge_algorithms_Rc4* self);

/** @brief Returns the next keystream byte.
 *  @param self The stream.
 *  @return The byte. */
DATAMUNGE_C_API uint8_t datamunge_algorithms_Rc4_next(datamunge_algorithms_Rc4* self);

/** @brief Snapshots the raw state.
 *  @param self The stream.
 *  @return The state copy. */
DATAMUNGE_C_API datamunge_algorithms_Rc4State datamunge_algorithms_Rc4_state(const datamunge_algorithms_Rc4* self);

/** @brief The first n keystream bytes.
 *  @param key Nonempty raw key.
 *  @param n Byte count, at most 1000000.
 *  @param out Caller buffer of n bytes.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an empty key; DATAMUNGE_LENGTH_ERROR for n > 1000000. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rc4_keystream(datamunge_text key, size_t n, uint8_t* out);

/** @brief XORs data with the keystream (encryption and decryption are the same).
 *  @param key Nonempty raw key.
 *  @param data Data bytes, at most 1000000.
 *  @param out Caller buffer of data.size bytes (may alias data.data).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an empty key; DATAMUNGE_LENGTH_ERROR for oversized data. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rc4_encrypt(datamunge_text key, datamunge_text data, char* out);

/** @brief Full KSA/PRGA history for n output bytes.
 *  @param key Nonempty raw key.
 *  @param n Output byte count.
 *  @param options Output/history caps.
 *  @param out Receives the trace; release with datamunge_algorithms_Rc4Trace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an empty key; DATAMUNGE_LENGTH_ERROR when a
 *          cap is exceeded; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rc4_trace(datamunge_text key, size_t n,
                                                                datamunge_algorithms_Rc4Options options,
                                                                datamunge_algorithms_Rc4Trace* out);

/** @brief Releases a trace's arrays (NULL is accepted).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_Rc4Trace_free(datamunge_algorithms_Rc4Trace* trace);

/** @brief Counts the second keystream byte over count deterministic keys.
 *  @param count Key count (at most 2^32-1).
 *  @param max_keys Cap on count; zero disables it.
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR when a cap is exceeded; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rc4_second_byte_study(size_t count, size_t max_keys,
                                                                            datamunge_algorithms_Rc4BiasStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RC4_H */
