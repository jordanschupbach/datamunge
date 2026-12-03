/** @file exp_golomb.h
 *  @brief Order-k exponential-Golomb coding of 64-bit unsigned integers: emission, bounded-prefix
 *         parsing, word spans, work counts and size summaries.
 *
 *  Bit sequences are arrays of bytes, one bit per byte (0 or 1; decoders treat nonzero as 1), first
 *  bit first. The word of n with order k codes q = n >> k as m = floor(log2(q+1)) zeros followed by
 *  the m+1 binary digits of q+1, then the k low bits of n.
 *
 *  C++: datamunge/algorithms/exp_golomb.hpp wraps this API (datamunge::algorithms::exp_golomb_*).
 *
 *  Reference: J. Teuhola (1978), A compression method for clustered bit-vectors, Information
 *  Processing Letters 7(6), 308-311.
 */
#ifndef DATAMUNGE_ALGORITHMS_EXP_GOLOMB_H
#define DATAMUNGE_ALGORITHMS_EXP_GOLOMB_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Longest single word: 2*64+1+63 bits. */
#define DATAMUNGE_ALGORITHMS_EXP_GOLOMB_MAX_WORD_BITS 192

/** @brief Work counts. */
typedef struct datamunge_algorithms_ExpGolombWork {
  size_t values;           /**< Words emitted or parsed. */
  size_t zero_prefix_bits; /**< Zero-run positions. */
  size_t quotient_bits;    /**< Quotient payload positions, including the leading one. */
  size_t suffix_bits;      /**< Low-bit positions. */
  size_t bit_visits;       /**< Sum of the three. */
} datamunge_algorithms_ExpGolombWork;

/** @brief Boundaries of one word. */
typedef struct datamunge_algorithms_ExpGolombWord {
  uint64_t value;       /**< Value. */
  size_t begin;         /**< Zero-run start. */
  size_t payload_begin; /**< Leading one. */
  size_t suffix_begin;  /**< First low bit (end for order zero). */
  size_t end;           /**< Exclusive end. */
} datamunge_algorithms_ExpGolombWord;

/** @brief Size comparison with fixed-width binary. */
typedef struct datamunge_algorithms_ExpGolombSize {
  size_t values;      /**< Number of values. */
  size_t bits;        /**< Total coded bits. */
  uint64_t maximum;   /**< Largest value, 0 if empty. */
  size_t fixed_width; /**< max(1, bit width of maximum), 0 if empty. */
  size_t fixed_bits;  /**< values*fixed_width. */
  int order;          /**< Order. */
} datamunge_algorithms_ExpGolombSize;

/** @brief Complete encoding or decoding run. Release with datamunge_algorithms_ExpGolombTrace_free(). */
typedef struct datamunge_algorithms_ExpGolombTrace {
  int order;                                  /**< Order. */
  unsigned char* bits;                        /**< Output or input bits. */
  size_t bit_count;                           /**< Number of bits. */
  uint64_t* values;                           /**< Input or decoded values. */
  size_t value_count;                         /**< Number of values. */
  datamunge_algorithms_ExpGolombWord* words;  /**< One per value. */
  size_t word_count;                          /**< Number of words. */
  datamunge_algorithms_ExpGolombWork work;    /**< Work. */
  size_t consumed_bits;                       /**< Written or consumed prefix. */
  size_t captured_entries;                    /**< bits + 2*values. */
} datamunge_algorithms_ExpGolombTrace;

/** @brief Word length 2*floor(log2((n>>k)+1))+1+k.
 *  @param n Value.
 *  @param k Order in [0,63].
 *  @param out Receives the length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Exp-Golomb order must be in [0,63]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_code_length(uint64_t n, int k, size_t* out);

/** @brief Coded versus fixed-width size.
 *  @param values Values.
 *  @param count Number of values.
 *  @param k Order.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR on count overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_size(const uint64_t* values, size_t count, int k,
                                                                     datamunge_algorithms_ExpGolombSize* out);

/** @brief Renders bits as '0'/'1' text.
 *  @param bits Bits.
 *  @param count Number of bits.
 *  @param text Receives a NUL-terminated library-owned string (datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Exp-Golomb debug text limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_bit_string(const unsigned char* bits, size_t count,
                                                                           char** text);

/** @brief Writes one word for appending to a sequence of @p existing bits.
 *  @param n Value.
 *  @param k Order.
 *  @param existing Length of the sequence being appended to.
 *  @param word Receives the word; room for DATAMUNGE_ALGORITHMS_EXP_GOLOMB_MAX_WORD_BITS bytes.
 *  @param length Receives the word length.
 *  @param work Receives the work of this word.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("Exp-Golomb count overflow",
 *          "Exp-Golomb append limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_append(uint64_t n, int k, size_t existing,
                                                                       unsigned char* word, size_t* length,
                                                                       datamunge_algorithms_ExpGolombWork* work);

/** @brief Encodes values.
 *  @param values Values.
 *  @param count Number of values.
 *  @param k Order.
 *  @param bits Receives library-owned bits (datamunge_free()); NULL on failure.
 *  @param bit_count Receives their number.
 *  @param work Receives the work (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_encode(const uint64_t* values, size_t count, int k,
                                                                       unsigned char** bits, size_t* bit_count,
                                                                       datamunge_algorithms_ExpGolombWork* work);

/** @brief Parses at most @p count complete words from the front of @p bits.
 *  @param bits Bits.
 *  @param bit_count Number of bits.
 *  @param count Nonnegative word limit.
 *  @param k Order.
 *  @param values Receives library-owned values (datamunge_free()); NULL on failure.
 *  @param value_count Receives their number.
 *  @param consumed Receives the consumed prefix length.
 *  @param work Receives the work (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Exp-Golomb count must be nonnegative", "incomplete
 *          Exp-Golomb zero run", "incomplete Exp-Golomb quotient or suffix"); DATAMUNGE_OVERFLOW ("Exp-Golomb
 *          prefix exceeds native range", "Exp-Golomb quotient overflow", "Exp-Golomb value overflow");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_decode(const unsigned char* bits, size_t bit_count,
                                                                       int count, int k, uint64_t** values,
                                                                       size_t* value_count, size_t* consumed,
                                                                       datamunge_algorithms_ExpGolombWork* work);

/** @brief Encodes with word boundaries recorded.
 *  @param values Values.
 *  @param count Number of values.
 *  @param k Order.
 *  @param max_entries Cap on bits+2*count; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_exp_golomb_encode(), plus DATAMUNGE_LENGTH_ERROR ("Exp-Golomb capture limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_encode_trace(const uint64_t* values, size_t count, int k,
                                                                             size_t max_entries,
                                                                             datamunge_algorithms_ExpGolombTrace* out);

/** @brief Parses with word boundaries recorded.
 *  @param bits Bits.
 *  @param bit_count Number of bits.
 *  @param count Word limit.
 *  @param k Order.
 *  @param max_entries Cap on bits+2*values; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_exp_golomb_decode(), plus DATAMUNGE_LENGTH_ERROR ("Exp-Golomb capture limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exp_golomb_decode_trace(const unsigned char* bits, size_t bit_count,
                                                                             int count, int k, size_t max_entries,
                                                                             datamunge_algorithms_ExpGolombTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ExpGolombTrace_free(datamunge_algorithms_ExpGolombTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EXP_GOLOMB_H */
