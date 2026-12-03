/** @file fibonacci_coding.h
 *  @brief Full-positive-uint64 Fibonacci (Zeckendorf) coding, strict whole-frame parsing and spans.
 *
 *  Weights are 1, 2, 3, 5, ... (92 entries, F(2)..F(93)). A word is its greedy Zeckendorf digits,
 *  lowest weight first, followed by an extra 1; "11" terminates each word. Bits are stored one
 *  per byte (0 or 1).
 *
 *  C++: datamunge/algorithms/fibonacci_coding.hpp wraps this API.
 *
 *  Reference: Fraenkel and Klein (1996), Robust universal complete codes for transmission and
 *  compression, Discrete Applied Mathematics 64(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_FIBONACCI_CODING_H
#define DATAMUNGE_ALGORITHMS_FIBONACCI_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of representable coding weights. */
#define DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS 92
/** @brief Longest codeword in bits (92 payload bits plus the terminator). */
#define DATAMUNGE_ALGORITHMS_FIBONACCI_MAX_CODE_LENGTH 93

/** @brief Complete-value and bit counts from one codec pass. */
typedef struct datamunge_algorithms_FibonacciWork {
  size_t values;          /**< Complete values emitted or parsed. */
  size_t payload_bits;    /**< Payload positions. */
  size_t terminator_bits; /**< One per complete word. */
  size_t bit_visits;      /**< Payload plus terminator bits. */
} datamunge_algorithms_FibonacciWork;

/** @brief Encoded bits and work. Release with datamunge_algorithms_FibonacciEncoded_free(). */
typedef struct datamunge_algorithms_FibonacciEncoded {
  uint8_t* bits;                          /**< Bits (0/1 bytes, library-allocated). */
  size_t bit_count;                       /**< Number of bits. */
  datamunge_algorithms_FibonacciWork work; /**< Work counts. */
} datamunge_algorithms_FibonacciEncoded;

/** @brief Decoded values and work. Release with datamunge_algorithms_FibonacciDecoded_free(). */
typedef struct datamunge_algorithms_FibonacciDecoded {
  uint64_t* values;                       /**< Values (library-allocated). */
  size_t value_count;                     /**< Number of values. */
  datamunge_algorithms_FibonacciWork work; /**< Work counts. */
} datamunge_algorithms_FibonacciDecoded;

/** @brief Half-open span and delimiter of one complete word. */
typedef struct datamunge_algorithms_FibonacciWord {
  uint64_t value;         /**< Value of the word. */
  size_t begin;           /**< First payload bit. */
  size_t delimiter_begin; /**< Highest payload one (followed by the terminator one). */
  size_t end;             /**< One past the terminator. */
} datamunge_algorithms_FibonacciWord;

/** @brief Bits, values, word spans and work of one pass. Release with datamunge_algorithms_FibonacciTrace_free(). */
typedef struct datamunge_algorithms_FibonacciTrace {
  bool encoding;                           /**< True for encoding, false for parsing. */
  uint64_t* values;                        /**< Original or decoded values. */
  size_t value_count;                      /**< Number of values. */
  uint8_t* bits;                           /**< Emitted output or parsed input (0/1 bytes). */
  size_t bit_count;                        /**< Number of bits. */
  datamunge_algorithms_FibonacciWord* words; /**< Word spans in order. */
  size_t word_count;                       /**< Number of words. */
  datamunge_algorithms_FibonacciWork work;  /**< Work counts. */
  size_t captured_entries;                 /**< Logical entries B + 2N. */
} datamunge_algorithms_FibonacciTrace;

/** @brief Releases @p e's bits and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FibonacciEncoded_free(datamunge_algorithms_FibonacciEncoded* e);
/** @brief Releases @p d's values and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FibonacciDecoded_free(datamunge_algorithms_FibonacciDecoded* d);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FibonacciTrace_free(datamunge_algorithms_FibonacciTrace* t);

/** @brief Coding weight F(index+2).
 *  @return DATAMUNGE_OUT_OF_RANGE if index >= 92. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_coding_weight(size_t index, uint64_t* out);

/** @brief Codeword length of @p n, payload plus terminator.
 *  @return DATAMUNGE_INVALID_ARGUMENT if n == 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_code_length(uint64_t n, size_t* out);

/** @brief Writes the codeword of @p n into @p out (capacity DATAMUNGE_ALGORITHMS_FIBONACCI_MAX_CODE_LENGTH).
 *  @return DATAMUNGE_INVALID_ARGUMENT if n == 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_encode_value(uint64_t n, uint8_t* out, size_t* length);

/** @brief Encodes @p count positive values with work counts.
 *  @return DATAMUNGE_INVALID_ARGUMENT on a zero value; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_encode_work(const uint64_t* values, size_t count,
                                                                            datamunge_algorithms_FibonacciEncoded* out);

/** @brief Encodes and captures spans (max_entries 0 disables the B + 2N quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_encode_trace(const uint64_t* values, size_t count,
                                                                             size_t max_entries,
                                                                             datamunge_algorithms_FibonacciTrace* out);

/** @brief Parses every complete word of @p bits (0/1 bytes; any nonzero byte is a 1).
 *  @return DATAMUNGE_INVALID_ARGUMENT on an unfinished final word; DATAMUNGE_OVERFLOW past the uint64
 *          weights or value range; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_decode_work(const uint8_t* bits, size_t count,
                                                                            datamunge_algorithms_FibonacciDecoded* out);

/** @brief Parses and captures spans (max_entries 0 disables the B + 2N quota).
 *  @return As datamunge_algorithms_fibonacci_decode_work(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_decode_trace(const uint8_t* bits, size_t count,
                                                                             size_t max_entries,
                                                                             datamunge_algorithms_FibonacciTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FIBONACCI_CODING_H */
