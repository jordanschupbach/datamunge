/** @file golomb_coding.h
 *  @brief Golomb (and Rice) coding of unsigned 64-bit values: unary quotient, a zero terminator,
 *         then a truncated-binary remainder, with per-word records.
 *
 *  Bit sequences are arrays of one byte per bit (0 or 1; any nonzero byte reads as 1).
 *
 *  C++: datamunge/algorithms/golomb_coding.hpp wraps this API.
 *
 *  Reference: S. W. Golomb (1966), Run-length encodings, IEEE Transactions on Information Theory
 *  12(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_GOLOMB_CODING_H
#define DATAMUNGE_ALGORITHMS_GOLOMB_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Largest bit count a code may have (std::vector<bool>::max_size() of libstdc++). */
#define DATAMUNGE_ALGORITHMS_GOLOMB_MAX_BITS ((size_t)PTRDIFF_MAX - 63)

/** @brief One complete codeword. */
typedef struct datamunge_algorithms_GolombWord {
  uint64_t value;         /**< Encoded or decoded value. */
  uint64_t quotient;      /**< Unary one count. */
  uint64_t remainder;     /**< Remainder before truncated-binary mapping. */
  size_t begin;           /**< First unary bit position. */
  size_t remainder_begin; /**< First remainder bit, just after the unary zero. */
  size_t end;             /**< One past the codeword. */
} datamunge_algorithms_GolombWord;

/** @brief Encode/decode record. Release with datamunge_algorithms_GolombTrace_free(). */
typedef struct datamunge_algorithms_GolombTrace {
  unsigned char* bits;                    /**< Emitted bits, or the consumed input prefix. */
  size_t bit_count;                       /**< Number of bits. */
  datamunge_algorithms_GolombWord* words; /**< Codewords in order. */
  size_t word_count;                      /**< Number of codewords. */
  size_t unary_bits;                      /**< Unary positions including terminators. */
  size_t remainder_bits;                  /**< Remainder positions. */
} datamunge_algorithms_GolombTrace;

/** @brief Checks the divisor.
 *  @param M Divisor.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Golomb M must be positive") unless M > 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_parameter(int M);

/** @brief Bit width of M - 1 (the long remainder width). @param M Divisor. @return The width. */
DATAMUNGE_C_API unsigned datamunge_algorithms_golomb_width(int M);

/** @brief Truncated-binary cutoff 2^width - M. @param M Divisor. @return The cutoff. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_golomb_cutoff(int M);

/** @brief Remainder bits for @p n. @param n Value. @param M Positive divisor. @return The width. */
DATAMUNGE_C_API unsigned datamunge_algorithms_golomb_payload(uint64_t n, int M);

/** @brief Codeword length of @p n (M must already be valid).
 *  @param n Value.
 *  @param M Positive divisor.
 *  @param out Receives the length.
 *  @return DATAMUNGE_LENGTH_ERROR ("Golomb quotient size overflow", "Golomb size overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_length(uint64_t n, int M, size_t* out);

/** @brief Total code length of a sequence (M must already be valid).
 *  @param values Values.
 *  @param count Number of values.
 *  @param M Positive divisor.
 *  @param out Receives the bit count.
 *  @return As datamunge_algorithms_golomb_length(); DATAMUNGE_LENGTH_ERROR ("Golomb bit capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_total(const uint64_t* values, size_t count, int M,
                                                                   size_t* out);

/** @brief q * M + r with overflow checking.
 *  @param q Quotient.
 *  @param r Remainder.
 *  @param M Positive divisor.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OVERFLOW ("Golomb value overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_reconstruct(uint64_t q, uint64_t r, int M, uint64_t* out);

/** @brief Rice divisor 2^k.
 *  @param k Order, 0 <= k < 31.
 *  @param out Receives 2^k.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Rice order outside int parameter range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_rice_parameter(int k, int* out);

/** @brief Codeword length with the divisor checked first.
 *  @param n Value.
 *  @param M Divisor.
 *  @param out Receives the length.
 *  @return As datamunge_algorithms_golomb_parameter() and datamunge_algorithms_golomb_length(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_code_length(uint64_t n, int M, size_t* out);

/** @brief Encodes one value that will follow @p existing bits already in a sequence.
 *  @param n Value.
 *  @param M Divisor.
 *  @param existing Bits already present (positions in @p word are offset by it).
 *  @param bits Receives the library-allocated codeword bits (free with datamunge_free()).
 *  @param bit_count Receives the codeword length.
 *  @param word Receives the codeword record, or NULL.
 *  @return As datamunge_algorithms_golomb_code_length(); DATAMUNGE_LENGTH_ERROR ("Golomb size
 *          overflow", "Golomb bit capacity") when existing + length is too large; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_encode_value(uint64_t n, int M, size_t existing,
                                                                          unsigned char** bits, size_t* bit_count,
                                                                          datamunge_algorithms_GolombWord* word);

/** @brief Encodes a sequence.
 *  @param values Values.
 *  @param count Number of values.
 *  @param M Divisor.
 *  @param bits Receives library-allocated bits (free with datamunge_free(); NULL when empty).
 *  @param bit_count Receives the bit count.
 *  @return As datamunge_algorithms_golomb_parameter() and datamunge_algorithms_golomb_total();
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_encode(const uint64_t* values, size_t count, int M,
                                                                    unsigned char** bits, size_t* bit_count);

/** @brief Encodes a sequence recording every codeword.
 *  @param values Values.
 *  @param count Number of values.
 *  @param M Divisor.
 *  @param max_words Word cap (0 disables; C++ default 1000000).
 *  @param out Receives the trace (zeroed first).
 *  @return As datamunge_algorithms_golomb_encode(); DATAMUNGE_LENGTH_ERROR ("Golomb word quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_encode_trace(const uint64_t* values, size_t count, int M,
                                                                          size_t max_words,
                                                                          datamunge_algorithms_GolombTrace* out);

/** @brief Decodes up to @p count values, stopping early when the bits run out between words.
 *  @param bits Bits.
 *  @param bit_count Number of bits.
 *  @param M Divisor.
 *  @param count Requested values (nonnegative).
 *  @param values Receives library-allocated values (free with datamunge_free(); may be NULL when none).
 *  @param value_count Receives the number decoded.
 *  @return DATAMUNGE_INVALID_ARGUMENT (bad M, "Golomb count must be nonnegative", "truncated Golomb
 *          word"); DATAMUNGE_OVERFLOW ("Golomb quotient overflow", "Golomb value overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_decode(const unsigned char* bits, size_t bit_count, int M,
                                                                    int count, uint64_t** values, size_t* value_count);

/** @brief Decodes recording every codeword and the consumed prefix.
 *  @param bits Bits.
 *  @param bit_count Number of bits.
 *  @param M Divisor.
 *  @param count Requested values.
 *  @param max_words Word cap (0 disables).
 *  @param out Receives the trace (zeroed first).
 *  @return As datamunge_algorithms_golomb_decode(); DATAMUNGE_LENGTH_ERROR ("Golomb word quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golomb_decode_trace(const unsigned char* bits, size_t bit_count,
                                                                          int M, int count, size_t max_words,
                                                                          datamunge_algorithms_GolombTrace* out);

/** @brief Releases a trace (accepts NULL) and zeroes it. @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GolombTrace_free(datamunge_algorithms_GolombTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GOLOMB_CODING_H */
