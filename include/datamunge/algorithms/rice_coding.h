/** @file rice_coding.h
 *  @brief Rice (power-of-two Golomb) codeword traces and finite geometric-weight length studies.
 *
 *  C++: datamunge/algorithms/rice_coding.hpp wraps this API (datamunge::algorithms::rice_encode_trace,
 *  rice_decode_trace, rice_length_study).
 *
 *  Reference: Rice (1979), Some Practical Universal Noiseless Coding Techniques, JPL 79-22.
 */
#ifndef DATAMUNGE_ALGORITHMS_RICE_CODING_H
#define DATAMUNGE_ALGORITHMS_RICE_CODING_H

#include <datamunge/algorithms/golomb_coding.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One conditional expected length of actual Rice codewords (C++ RiceLengthRow). */
typedef struct datamunge_algorithms_RiceLengthRow {
  int k;               /**< Remainder bit count. */
  int parameter;       /**< Power-of-two Golomb parameter 2^k. */
  double mean_bits;    /**< Probability-weighted emitted word length. */
  double normalization; /**< Sum of the finite support weights. */
  size_t emitted_bits; /**< Encoded stream bits for the whole support. */
} datamunge_algorithms_RiceLengthRow;

/** @brief Encodes @p values with Rice parameter @p k and records every codeword.
 *
 *  @p out is overwritten; release it with datamunge_algorithms_GolombTrace_free().
 *  @param max_bits Emitted bit policy; zero disables.
 *  @return DATAMUNGE_INVALID_ARGUMENT for k outside 0..30, DATAMUNGE_LENGTH_ERROR when the
 *          encoded size overflows or exceeds @p max_bits, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rice_encode_trace(const uint64_t* values, size_t count, int k,
                                                                        size_t max_bits,
                                                                        datamunge_algorithms_GolombTrace* out);

/** @brief Decodes exactly @p count Rice codewords from @p bits (one byte per bit) and records them.
 *
 *  @p out is overwritten; release it with datamunge_algorithms_GolombTrace_free().
 *  @param max_bits Complete input bit policy; zero disables.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid k, negative count, truncated or missing words;
 *          DATAMUNGE_LENGTH_ERROR when the input exceeds @p max_bits; DATAMUNGE_OVERFLOW for an
 *          unrepresentable value; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rice_decode_trace(const unsigned char* bits, size_t bit_count,
                                                                        int k, int count, size_t max_bits,
                                                                        datamunge_algorithms_GolombTrace* out);

/** @brief Finite geometric-weight Rice length study for k = 0..max_k over the support 0..largest.
 *
 *  Weights are 2^(-n/half_life), normalized over the finite support. @p rows receives a
 *  library-allocated array of max_k + 1 rows (release with datamunge_free()).
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid k or half-life, DATAMUNGE_LENGTH_ERROR when
 *          @p largest exceeds 1000000 or a model exceeds @p max_bits, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rice_length_study(int max_k, size_t largest, double half_life,
                                                                        size_t max_bits,
                                                                        datamunge_algorithms_RiceLengthRow** rows,
                                                                        size_t* row_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RICE_CODING_H */
