/** @file range_coding.h
 *  @brief Carry-free 32-bit range coding with a static model (total at most 65536), counted byte
 *         renormalizations and optional per-symbol/per-byte register histories.
 *
 *  C++: datamunge/algorithms/range_coding.hpp wraps this API (datamunge::algorithms::
 *  range_encode_run, range_encode_trace, range_decode_run, range_decode_trace, range_encode,
 *  range_decode, range_frequency_pattern).
 *
 *  Reference: Martin (1979), Range encoding; Subbotin's carry-less range coder.
 */
#ifndef DATAMUNGE_ALGORITHMS_RANGE_CODING_H
#define DATAMUNGE_ALGORITHMS_RANGE_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 1000000, 1000000, 65536, 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_RangeCodingOptions {
  size_t max_symbols;       /**< Symbols to code. */
  size_t max_bytes;         /**< Input/output bytes, including the four-byte flush. */
  size_t max_alphabet;      /**< Model entries. */
  size_t max_trace_entries; /**< Symbol records plus byte-shift records. */
} datamunge_algorithms_RangeCodingOptions;

/** @brief One byte shift. */
typedef struct datamunge_algorithms_RangeByteStep {
  uint32_t low_before;     /**< low before correction/shift. */
  uint32_t range_before;   /**< range before the optional correction. */
  uint32_t adjusted_range; /**< range used by the shift. */
  bool corrected;          /**< Bottom-range correction ran. */
  uint8_t byte;            /**< Emitted or consumed byte. */
  uint32_t low_after;      /**< low after the shift. */
  uint32_t range_after;    /**< range after the shift. */
  uint32_t code_before;    /**< Decoder code before (0 when encoding). */
  uint32_t code_after;     /**< Decoder code after (0 when encoding). */
} datamunge_algorithms_RangeByteStep;

/** @brief One symbol subdivision; its shifts are result->shifts[shift_offset .. + shift_count). */
typedef struct datamunge_algorithms_RangeSymbolStep {
  int symbol;             /**< Symbol id. */
  uint32_t low_before;    /**< low before. */
  uint32_t range_before;  /**< range before. */
  uint32_t unit;          /**< range_before / total. */
  uint32_t low_narrowed;  /**< low after narrowing. */
  uint32_t range_narrowed;/**< range after narrowing. */
  uint32_t low_after;     /**< low after renormalization. */
  uint32_t range_after;   /**< range after renormalization. */
  uint32_t code_before;   /**< Decoder code before (0 when encoding). */
  uint32_t code_after;    /**< Decoder code after. */
  size_t position_before; /**< Stream position before. */
  size_t position_after;  /**< Stream position after. */
  size_t shift_offset;    /**< First shift record. */
  size_t shift_count;     /**< Number of shift records. */
} datamunge_algorithms_RangeSymbolStep;

/** @brief Coding outcome. Release with datamunge_algorithms_RangeCodingResult_free(). */
typedef struct datamunge_algorithms_RangeCodingResult {
  int* symbols;                                /**< Decoded symbols (decoding only). */
  size_t symbol_count;                         /**< Number of decoded symbols. */
  uint8_t* bytes;                              /**< Encoded stream (encoding only). */
  size_t byte_count;                           /**< Number of encoded bytes. */
  uint32_t* cumulative;                        /**< Model prefix (alphabet + 1 entries). */
  size_t cumulative_count;                     /**< alphabet + 1. */
  datamunge_algorithms_RangeSymbolStep* steps; /**< Symbol records (trace only). */
  size_t step_count;                           /**< Number of symbol records. */
  datamunge_algorithms_RangeByteStep* shifts;  /**< All byte-shift records. */
  size_t shift_total;                          /**< Number of byte-shift records. */
  bool decoding;                               /**< Decoded rather than encoded. */
  size_t renormalizations;                     /**< Byte shifts (excluding flush/initialization). */
  size_t stream_position;                      /**< Bytes produced or consumed. */
  uint32_t final_low;                          /**< low after the last symbol (before flush). */
  uint32_t final_range;                        /**< range after the last symbol. */
  uint32_t final_code;                         /**< Final decoder code (0 when encoding). */
} datamunge_algorithms_RangeCodingResult;

/** @brief Encodes @p symbols with the static model @p frequencies (plus a four-byte flush).
 *  @param symbols Symbol ids (each with positive frequency).
 *  @param count Number of symbols.
 *  @param frequencies Nonnegative counts, total in [1, 65536].
 *  @param alphabet Number of model entries.
 *  @param options Caps.
 *  @param capture Whether to record steps.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("range coding: empty model", "range coding:
 *          model total exceeds65536", "range coding: zero total", "range coding:
 *          invalid/zero-frequency symbol"); DATAMUNGE_LENGTH_ERROR ("range coding: alphabet policy",
 *          "range coding: symbol policy", "range coding: output byte policy", "range coding: history
 *          policy"); DATAMUNGE_RUNTIME_ERROR ("range coding: zero subdivision"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_range_encode(const int* symbols, size_t count,
                                                                   const uint32_t* frequencies, size_t alphabet,
                                                                   const datamunge_algorithms_RangeCodingOptions* options,
                                                                   bool capture,
                                                                   datamunge_algorithms_RangeCodingResult* out);

/** @brief Decodes @p count symbols from @p bytes (four initialization bytes, no zero padding).
 *  @param bytes Stream.
 *  @param byte_count Stream length.
 *  @param frequencies Model used for encoding.
 *  @param alphabet Number of model entries.
 *  @param count Symbols to decode.
 *  @param options Caps.
 *  @param capture Whether to record steps.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; model errors as for encoding; DATAMUNGE_LENGTH_ERROR ("range coding:
 *          input byte policy", ...); DATAMUNGE_RUNTIME_ERROR ("range coding: truncated byte
 *          stream", "range coding: quotient outside model", "range coding: invalid decoded
 *          symbol"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_range_decode(const uint8_t* bytes, size_t byte_count,
                                                                   const uint32_t* frequencies, size_t alphabet,
                                                                   size_t count,
                                                                   const datamunge_algorithms_RangeCodingOptions* options,
                                                                   bool capture,
                                                                   datamunge_algorithms_RangeCodingResult* out);

/** @brief Symbol 0 frequencies[0] times, symbol 1 frequencies[1] times, ..., repeated.
 *  @param frequencies Model (validated with the default alphabet cap 65536).
 *  @param alphabet Number of model entries.
 *  @param repetitions Pattern repetitions.
 *  @param max_symbols Cap (C++ default 1000000; zero disables).
 *  @param out Receives the symbols (free with datamunge_free(); NULL when empty).
 *  @param out_count Receives the number of symbols.
 *  @return DATAMUNGE_OK; model errors; DATAMUNGE_LENGTH_ERROR ("range pattern: complete allocation
 *          policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_range_frequency_pattern(const uint32_t* frequencies,
                                                                              size_t alphabet, size_t repetitions,
                                                                              size_t max_symbols, int** out,
                                                                              size_t* out_count);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_RangeCodingResult_free(datamunge_algorithms_RangeCodingResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RANGE_CODING_H */
