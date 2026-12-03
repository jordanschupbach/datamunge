/** @file elias_gamma.h
 *  @brief Elias gamma coding of positive 64-bit integers as '0'/'1' character strings: emission,
 *         strict complete parsing, word spans, work counts and size summaries.
 *
 *  The gamma word of n with binary width w is w-1 zeros followed by the w binary digits of n.
 *
 *  C++: datamunge/algorithms/elias_gamma.hpp wraps this API (datamunge::algorithms::elias_gamma_*).
 *
 *  Reference: P. Elias (1975), Universal codeword sets and representations of the integers,
 *  IEEE Transactions on Information Theory 21(2), 194-203.
 */
#ifndef DATAMUNGE_ALGORITHMS_ELIAS_GAMMA_H
#define DATAMUNGE_ALGORITHMS_ELIAS_GAMMA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts. */
typedef struct datamunge_algorithms_GammaWork {
  size_t values;           /**< Words emitted or parsed. */
  size_t zero_prefix_bits; /**< Sum of zero-prefix lengths. */
  size_t payload_bits;     /**< Sum of binary widths. */
  size_t bit_visits;       /**< zero_prefix_bits + payload_bits. */
} datamunge_algorithms_GammaWork;

/** @brief Span of one complete word. */
typedef struct datamunge_algorithms_GammaWord {
  uint64_t value;       /**< Value. */
  size_t begin;         /**< Prefix start. */
  size_t payload_begin; /**< Leading one. */
  size_t end;           /**< Exclusive end. */
} datamunge_algorithms_GammaWord;

/** @brief Size comparison with fixed-width binary. */
typedef struct datamunge_algorithms_GammaSizeSummary {
  size_t values;      /**< Number of values. */
  uint64_t maximum;   /**< Largest value, 0 if empty. */
  size_t gamma_bits;  /**< Total gamma length. */
  size_t fixed_width; /**< Width of the maximum, 0 if empty. */
  size_t fixed_bits;  /**< values*fixed_width. */
} datamunge_algorithms_GammaSizeSummary;

/** @brief Complete encoding or decoding run. Release with datamunge_algorithms_GammaTrace_free(). */
typedef struct datamunge_algorithms_GammaTrace {
  bool encoding;                         /**< True for emission, false for parsing. */
  uint64_t* values;                      /**< Input or decoded values. */
  size_t value_count;                    /**< Number of values. */
  char* bits;                            /**< NUL-terminated output or input bits. */
  size_t bit_count;                      /**< Number of bits. */
  datamunge_algorithms_GammaWord* words; /**< One span per value. */
  size_t word_count;                     /**< Number of spans. */
  datamunge_algorithms_GammaWork work;   /**< Work. */
  size_t captured_entries;               /**< bits + 2*values. */
} datamunge_algorithms_GammaTrace;

/** @brief Gamma length 2*bit_width(n)-1.
 *  @param n Positive value.
 *  @param out Receives the length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gamma coding requires positive integers"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_code_length(uint64_t n, size_t* out);

/** @brief Gamma versus fixed-width size.
 *  @param values Positive values.
 *  @param count Number of values.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT on zero; DATAMUNGE_LENGTH_ERROR on count overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_size_summary(const uint64_t* values, size_t count,
                                                                              datamunge_algorithms_GammaSizeSummary* out);

/** @brief Encodes values.
 *  @param values Positive values.
 *  @param count Number of values.
 *  @param bits Receives a NUL-terminated library-owned string (datamunge_free()); NULL on failure.
 *  @param bit_count Receives its length.
 *  @param work Receives the work (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_encode(const uint64_t* values, size_t count, char** bits,
                                                                        size_t* bit_count,
                                                                        datamunge_algorithms_GammaWork* work);

/** @brief Strictly parses a complete bit string.
 *  @param bits '0'/'1' characters.
 *  @param values Receives library-owned values (datamunge_free()); NULL on failure.
 *  @param count Receives the number of values.
 *  @param work Receives the work (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gamma bit string must contain only zero and one",
 *          "truncated gamma zero prefix", "truncated gamma binary payload"); DATAMUNGE_OVERFLOW ("gamma prefix
 *          requires more than 64 value bits"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_decode(datamunge_text bits, uint64_t** values, size_t* count,
                                                                        datamunge_algorithms_GammaWork* work);

/** @brief Encodes with spans recorded.
 *  @param values Positive values.
 *  @param count Number of values.
 *  @param max_entries Cap on bits+2*count; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_elias_gamma_encode(), plus DATAMUNGE_LENGTH_ERROR ("gamma capture limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_encode_trace(const uint64_t* values, size_t count,
                                                                              size_t max_entries,
                                                                              datamunge_algorithms_GammaTrace* out);

/** @brief Parses with spans recorded.
 *  @param bits '0'/'1' characters.
 *  @param max_entries Cap on bits+2*values; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_elias_gamma_decode(), plus DATAMUNGE_LENGTH_ERROR ("gamma capture limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elias_gamma_decode_trace(datamunge_text bits, size_t max_entries,
                                                                              datamunge_algorithms_GammaTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GammaTrace_free(datamunge_algorithms_GammaTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ELIAS_GAMMA_H */
