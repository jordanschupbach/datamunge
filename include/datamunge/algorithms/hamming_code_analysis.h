/** @file hamming_code_analysis.h
 *  @brief Exhaustive Hamming(7,4) codebook audit and the binary symmetric channel recovery model.
 *
 *  C++: datamunge/algorithms/hamming_code_analysis.hpp wraps this API
 *  (datamunge::algorithms::hamming74_audit, hamming74_bsc_recovery).
 */
#ifndef DATAMUNGE_ALGORITHMS_HAMMING_CODE_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HAMMING_CODE_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Codebook and decoder outcomes grouped by actual channel error weight (indices 0..7). */
typedef struct datamunge_algorithms_Hamming74Audit {
  int codewords[16][7];        /**< Codeword of nibble id 0..15 (d1 most significant). */
  size_t codeword_weights[8];  /**< Codeword counts by number of set bits. */
  int minimum_distance;        /**< Smallest Hamming distance among the 120 codeword pairs. */
  size_t patterns[8];          /**< Transmitted-word/mask pairs per error weight. */
  size_t nonzero_syndromes[8]; /**< Pairs whose received syndrome is nonzero. */
  size_t recovered[8];         /**< Pairs whose decoded data equal the transmitted data. */
} datamunge_algorithms_Hamming74Audit;

/** @brief Exhaustively audits the Hamming(7,4) codec: 16 codewords, 120 pair distances and
 *         2048 word/mask decodings.
 *  @param out Receives the audit.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_audit(datamunge_algorithms_Hamming74Audit* out);

/** @brief Block recovery probability (1-p)^7 + 7p(1-p)^6 on a binary symmetric channel.
 *  @param p Per-bit flip probability in [0, 1].
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSC probability outside [0,1]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming74_bsc_recovery(double p, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HAMMING_CODE_ANALYSIS_H */
