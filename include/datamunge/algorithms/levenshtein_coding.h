/** @file levenshtein_coding.h
 *  @brief Levenshtein universal code for unsigned 64-bit integers (encoder and exact-prefix parser).
 *
 *  A value n > 0 is written as c ones, a zero, then the recursive explicit-bit blocks of n's
 *  bit-length chain; zero is the single bit 0. Bits are 0/1 bytes.
 *
 *  C++: datamunge/algorithms/levenshtein_coding.hpp wraps this API (datamunge::algorithms::
 *  levenshtein_encode_value, levenshtein_encode, levenshtein_decode, levenshtein_encode_trace,
 *  levenshtein_decode_trace).
 *
 *  Reference: V. I. Levenshtein (1968), On the redundancy and delay of separable codes for the
 *  natural numbers, Problems of Cybernetics 20, 173-179.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEVENSHTEIN_CODING_H
#define DATAMUNGE_ALGORITHMS_LEVENSHTEIN_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One explicit-bit block of a codeword. */
typedef struct datamunge_algorithms_LevenshteinCodeBlock {
  size_t begin;   /**< First bit offset in the stream. */
  size_t width;   /**< Number of explicit low bits, in [0, 63]. */
  uint64_t value; /**< Block value including the implicit leading one. */
} datamunge_algorithms_LevenshteinCodeBlock;

/** @brief One codeword; its blocks are trace.blocks[block_offset .. block_offset + block_count). */
typedef struct datamunge_algorithms_LevenshteinCodeword {
  uint64_t value;      /**< Encoded or parsed value. */
  size_t begin;        /**< First bit offset. */
  size_t end;          /**< One past the last bit. */
  size_t unary_ones;   /**< Leading ones before the delimiter (0 for value 0). */
  size_t block_offset; /**< Index of the first block in the trace. */
  size_t block_count;  /**< Number of blocks (implicit width-0 block included for positive values). */
} datamunge_algorithms_LevenshteinCodeword;

/** @brief Work counters. */
typedef struct datamunge_algorithms_LevenshteinCodingWork {
  size_t values;       /**< Complete values emitted or parsed. */
  size_t unary_bits;   /**< Count-prefix ones plus delimiters. */
  size_t payload_bits; /**< Explicit block bits. */
  size_t bit_visits;   /**< unary_bits + payload_bits. */
} datamunge_algorithms_LevenshteinCodingWork;

/** @brief Encoding or decoding record. Release with datamunge_algorithms_LevenshteinCodingTrace_free(). */
typedef struct datamunge_algorithms_LevenshteinCodingTrace {
  uint8_t* bits;                                     /**< Emitted stream or complete decoder input. */
  size_t bit_count;                                  /**< Number of bits. */
  uint64_t* values;                                  /**< Encoded values or decoded prefix. */
  size_t value_count;                                /**< Number of values. */
  datamunge_algorithms_LevenshteinCodeword* words;   /**< Words in order. */
  size_t word_count;                                 /**< Number of words. */
  datamunge_algorithms_LevenshteinCodeBlock* blocks; /**< All blocks, grouped by word. */
  size_t block_count;                                /**< Number of blocks. */
  datamunge_algorithms_LevenshteinCodingWork work;   /**< Counters. */
  size_t consumed_bits;                              /**< Emitted size or parsed prefix end. */
  bool decoding;                                     /**< Whether this records decoding. */
  size_t captured_entries;                           /**< Bit, value, word and block records. */
} datamunge_algorithms_LevenshteinCodingTrace;

/** @brief Encodes a value sequence.
 *  @param values Values.
 *  @param count Number of values.
 *  @param bits Receives the library-allocated stream (release with datamunge_free()).
 *  @param bit_count Receives the number of bits.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_encode(const uint64_t* values, size_t count,
                                                                         uint8_t** bits, size_t* bit_count);

/** @brief Decodes exactly @p count leading codewords.
 *  @param bits Stream (0/1 bytes).
 *  @param bit_count Number of bits.
 *  @param count Number of words, in [0, bit_count].
 *  @param values Caller buffer for @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Levenshtein exact nonnegative word count", "truncated
 *          Levenshtein codeword", "Levenshtein unary depth exceeds uint64 domain", "Levenshtein block
 *          width/extent"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_decode(const uint8_t* bits, size_t bit_count,
                                                                         int count, uint64_t* values);

/** @brief Encodes with every bit, word and block recorded.
 *  @param values Values.
 *  @param count Number of values.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Levenshtein coding actual capture quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_encode_trace(
    const uint64_t* values, size_t count, size_t max_entries, datamunge_algorithms_LevenshteinCodingTrace* out);

/** @brief Decodes with the input, words and blocks recorded.
 *  @param bits Stream (0/1 bytes).
 *  @param bit_count Number of bits.
 *  @param count Number of words.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_levenshtein_decode(), plus DATAMUNGE_INVALID_ARGUMENT ("Levenshtein negative
 *          count") and DATAMUNGE_LENGTH_ERROR ("Levenshtein coding actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levenshtein_decode_trace(
    const uint8_t* bits, size_t bit_count, int count, size_t max_entries,
    datamunge_algorithms_LevenshteinCodingTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LevenshteinCodingTrace_free(datamunge_algorithms_LevenshteinCodingTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEVENSHTEIN_CODING_H */
