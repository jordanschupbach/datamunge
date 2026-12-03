/** @file hamming_code.h
 *  @brief Hamming(7,4) single-error-correcting code: encode, syndrome, decode and a decoder trace.
 *
 *  Codewords use the classic layout p1 p2 d1 p4 d2 d3 d4 (one-based positions 1..7); every
 *  component must be 0 or 1.
 *
 *  C++: datamunge/algorithms/hamming_code.hpp wraps this API.
 *
 *  Reference: R. W. Hamming (1950), Error detecting and error correcting codes, Bell System
 *  Technical Journal 29(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_HAMMING_CODE_H
#define DATAMUNGE_ALGORITHMS_HAMMING_CODE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Decoder result. */
typedef struct datamunge_algorithms_Hamming74Decoded {
  int data[4];        /**< Positions 3, 5, 6, 7 after any applied flip. */
  int error_position; /**< Nonzero syndrome 1..7 taken as the flip location, otherwise 0. */
  int corrected;      /**< Nonzero when a flip was applied. */
} datamunge_algorithms_Hamming74Decoded;

/** @brief One parity check (p1, p2 or p4). */
typedef struct datamunge_algorithms_Hamming74Parity {
  int positions[4]; /**< Visited one-based positions. */
  int bits[4];      /**< Bits read there. */
  int prefix[4];    /**< Sequential XOR prefixes; the last is the check output. */
} datamunge_algorithms_Hamming74Parity;

/** @brief Decoder work. */
typedef struct datamunge_algorithms_Hamming74Work {
  size_t parity_bit_visits; /**< Parity input reads (12). */
  size_t parity_xors;       /**< Sequential check XORs (9). */
  size_t flips;             /**< Applied correcting flips (0 or 1). */
  size_t data_reads;        /**< Extracted data positions (4). */
} datamunge_algorithms_Hamming74Work;

/** @brief Complete decoder trace. */
typedef struct datamunge_algorithms_Hamming74Trace {
  int received[7];                                 /**< Decoder input. */
  datamunge_algorithms_Hamming74Parity checks[3];  /**< p1, p2, p4 records. */
  int syndrome;                                    /**< p1 + 2 p2 + 4 p4. */
  int corrected_word[7];                           /**< Word after the flip. */
  datamunge_algorithms_Hamming74Decoded decoded;   /**< The decoder result. */
  datamunge_algorithms_Hamming74Work work;         /**< Decoder work. */
} datamunge_algorithms_Hamming74Trace;

/** @brief Encodes four data bits.
 *  @param data Data bits d1..d4.
 *  @param out Receives the seven-bit codeword.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hamming(7,4) requires binary components"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_encode(const int data[4], int out[7]);

/** @brief Syndrome of a binary word.
 *  @param word Seven bits.
 *  @param out Receives the syndrome 0..7.
 *  @return DATAMUNGE_INVALID_ARGUMENT for non-binary components. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_syndrome(const int word[7], int* out);

/** @brief Syndrome without validation (components are used as given), optionally recording the
 *         parity checks, syndrome and parity work into @p trace.
 *  @param word Seven components.
 *  @param trace Trace to fill, or NULL.
 *  @return p1 + 2 p2 + 4 p4. */
DATAMUNGE_C_API int datamunge_algorithms_hamming74_raw_syndrome(const int word[7],
                                                                datamunge_algorithms_Hamming74Trace* trace);

/** @brief Decodes a word, flipping the bit the syndrome names.
 *  @param word Seven bits.
 *  @param out Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT for non-binary components. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_decode(const int word[7],
                                                                       datamunge_algorithms_Hamming74Decoded* out);

/** @brief datamunge_algorithms_hamming74_decode() recording the whole decoder run.
 *  @param word Seven bits.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_INVALID_ARGUMENT for non-binary components. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_decode_trace(const int word[7],
                                                                             datamunge_algorithms_Hamming74Trace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HAMMING_CODE_H */
