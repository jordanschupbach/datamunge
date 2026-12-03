/** @file arithmetic_coding.h
 *  @brief Arithmetic coding: a 32-bit integer coder with carry-free renormalization (E1/E2/E3
 *         scaling, bit-plus-follow), static, adaptive and context models, and code-length helpers.
 *
 *  Bit streams are arrays of bytes holding 0 or 1, one per bit. Model totals are at most 2^30.
 *
 *  C++: datamunge/algorithms/arithmetic_coding.hpp wraps this API.
 *
 *  Reference: Witten, Neal and Cleary (1987), Arithmetic coding for data compression, CACM 30(6).
 */
#ifndef DATAMUNGE_ALGORITHMS_ARITHMETIC_CODING_H
#define DATAMUNGE_ALGORITHMS_ARITHMETIC_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Upper bound on the bits one encode call emits beyond the pending count. */
#define DATAMUNGE_ALGORITHMS_ARITHMETIC_ENCODE_SLACK 64

/** @brief Incremental encoder state (plain value; initialize with datamunge_algorithms_ArithmeticEncoder_init()). */
typedef struct datamunge_algorithms_ArithmeticEncoder {
  uint64_t low;   /**< Lower end of the interval. */
  uint64_t high;  /**< Upper end of the interval (inclusive). */
  size_t pending; /**< Bits deferred by middle-straddling (E3) scaling. */
} datamunge_algorithms_ArithmeticEncoder;

/** @brief Incremental decoder state over a caller-owned bit array (plain value). */
typedef struct datamunge_algorithms_ArithmeticDecoder {
  size_t pos;     /**< Index of the next unread bit. */
  uint64_t low;   /**< Lower end of the interval. */
  uint64_t high;  /**< Upper end of the interval (inclusive). */
  uint64_t value; /**< The 32 code bits in view. */
} datamunge_algorithms_ArithmeticDecoder;

/** @brief Adaptive frequency model over caller-owned counts (all at least one). */
typedef struct datamunge_algorithms_AdaptiveFrequencyModel {
  uint64_t* counts;     /**< Count of each symbol. */
  size_t alphabet_size; /**< Number of symbols. */
  uint64_t total;       /**< Sum of counts. */
  uint64_t max_total;   /**< Halve all counts when total exceeds this. */
} datamunge_algorithms_AdaptiveFrequencyModel;

/** @brief Context selector: *out = context of the next symbol given the already-coded
 *         @p history. A non-OK status stops coding and is returned. */
typedef datamunge_status (*datamunge_algorithms_ArithmeticContext)(const int* history, size_t size, void* user,
                                                                   int* out);

/** @brief Starts an encoder on the full interval.  @param enc The encoder. */
DATAMUNGE_C_API void datamunge_algorithms_ArithmeticEncoder_init(datamunge_algorithms_ArithmeticEncoder* enc);

/** @brief Narrows to the slice [cum_low, cum_high) of @p total and renormalizes.
 *  @param enc The encoder.
 *  @param cum_low Slice start.
 *  @param cum_high Slice end.
 *  @param total Model total (at most 2^30).
 *  @param out Receives emitted bits; room for enc->pending + DATAMUNGE_ALGORITHMS_ARITHMETIC_ENCODE_SLACK.
 *  @param written Receives the number of bits written.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("ArithmeticEncoder::encode: empty or
 *          invalid slice"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ArithmeticEncoder_encode(
    datamunge_algorithms_ArithmeticEncoder* enc, uint64_t cum_low, uint64_t cum_high, uint64_t total, uint8_t* out,
    size_t* written);

/** @brief Flushes the disambiguating bits (enc->pending + 2 of them).
 *  @param enc The encoder.
 *  @param out Receives the bits.
 *  @return The number of bits written. */
DATAMUNGE_C_API size_t datamunge_algorithms_ArithmeticEncoder_finish(datamunge_algorithms_ArithmeticEncoder* enc,
                                                                     uint8_t* out);

/** @brief Starts a decoder, reading the first 32 bits (missing bits read as zero).
 *  @param dec The decoder.
 *  @param bits The bit stream.
 *  @param size Its length. */
DATAMUNGE_C_API void datamunge_algorithms_ArithmeticDecoder_init(datamunge_algorithms_ArithmeticDecoder* dec,
                                                                 const uint8_t* bits, size_t size);

/** @brief The cumulative count the code points at, in [0, total).
 *  @param dec The decoder.
 *  @param total Model total.
 *  @return The target. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_ArithmeticDecoder_target(const datamunge_algorithms_ArithmeticDecoder* dec,
                                                                       uint64_t total);

/** @brief Removes the decoded slice and renormalizes.
 *  @param dec The decoder.
 *  @param bits The bit stream.
 *  @param size Its length.
 *  @param cum_low Slice start.
 *  @param cum_high Slice end.
 *  @param total Model total.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("ArithmeticDecoder::consume: total must
 *          be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ArithmeticDecoder_consume(
    datamunge_algorithms_ArithmeticDecoder* dec, const uint8_t* bits, size_t size, uint64_t cum_low,
    uint64_t cum_high, uint64_t total);

/** @brief Validates a model's parameters (counts are not touched).
 *  @param alphabet_size Number of symbols.
 *  @param max_total Halving threshold.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("AdaptiveFrequencyModel: empty alphabet",
 *          "AdaptiveFrequencyModel: max_total must be in [2K, 2^30]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_check(size_t alphabet_size,
                                                                                   uint64_t max_total);

/** @brief Sum of the counts of symbols below @p symbol (clamped to the alphabet).
 *  @param model The model.
 *  @param symbol The symbol.
 *  @return The cumulative count. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_AdaptiveFrequencyModel_cum_low(
    const datamunge_algorithms_AdaptiveFrequencyModel* model, int symbol);

/** @brief cum_low(symbol) + count(symbol).
 *  @param model The model.
 *  @param symbol The symbol.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE for a symbol outside the alphabet. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_cum_high(
    const datamunge_algorithms_AdaptiveFrequencyModel* model, int symbol, uint64_t* out);

/** @brief count(symbol) / total.
 *  @param model The model.
 *  @param symbol The symbol.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE for a symbol outside the alphabet. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_probability(
    const datamunge_algorithms_AdaptiveFrequencyModel* model, int symbol, double* out);

/** @brief The symbol whose cumulative slice contains @p target (the last symbol if none).
 *  @param model The model.
 *  @param target The target.
 *  @return The symbol. */
DATAMUNGE_C_API int datamunge_algorithms_AdaptiveFrequencyModel_find(
    const datamunge_algorithms_AdaptiveFrequencyModel* model, uint64_t target);

/** @brief Counts one occurrence of @p symbol, halving all counts (rounding up) past max_total.
 *  @param model The model.
 *  @param symbol The symbol.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE for a symbol outside the alphabet. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_update(
    datamunge_algorithms_AdaptiveFrequencyModel* model, int symbol);

/** @brief Encodes with a static frequency table.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param freq Frequencies (total in [1, 2^30]).
 *  @param alphabet_size Length of freq.
 *  @param bits Receives the bits (datamunge_alloc; release with datamunge_free()).
 *  @param bit_count Receives the number of bits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arithmetic coding: frequency total must be
 *          in [1, 2^30]", "arithmetic coding: symbol S is out of range or has zero frequency");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_encode(const int* symbols, size_t count,
                                                                        const uint32_t* freq, size_t alphabet_size,
                                                                        uint8_t** bits, size_t* bit_count);

/** @brief Decodes @p count symbols with a static frequency table.
 *  @param bits The bit stream.
 *  @param bit_count Its length.
 *  @param freq Frequencies.
 *  @param alphabet_size Length of freq.
 *  @param count Symbols to decode (none when <= 0).
 *  @param out Receives the symbols (caller buffer of max(count, 0)).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for a bad frequency total. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_decode(const uint8_t* bits, size_t bit_count,
                                                                        const uint32_t* freq, size_t alphabet_size,
                                                                        int count, int* out);

/** @brief Encodes with one adaptive model per context.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param alphabet_size Alphabet size.
 *  @param context Context selector, or NULL for a single context 0.
 *  @param user Passed to @p context.
 *  @param num_contexts Number of contexts (at least 1).
 *  @param bits Receives the bits (datamunge_alloc; release with datamunge_free()).
 *  @param bit_count Receives the number of bits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arithmetic coding: need at least one
 *          context", model errors, "arithmetic_encode_adaptive: symbol out of range",
 *          "arithmetic coding: context C out of range"); DATAMUNGE_NO_MEMORY; or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_encode_adaptive(
    const int* symbols, size_t count, size_t alphabet_size, datamunge_algorithms_ArithmeticContext context, void* user,
    size_t num_contexts, uint8_t** bits, size_t* bit_count);

/** @brief Decodes @p count symbols coded by datamunge_algorithms_arithmetic_encode_adaptive().
 *  @param bits The bit stream.
 *  @param bit_count Its length.
 *  @param alphabet_size Alphabet size.
 *  @param count Symbols to decode.
 *  @param context Context selector or NULL.
 *  @param user Passed to @p context.
 *  @param num_contexts Number of contexts.
 *  @param out Receives the symbols (caller buffer of max(count, 0)).
 *  @return As datamunge_algorithms_arithmetic_encode_adaptive(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_decode_adaptive(
    const uint8_t* bits, size_t bit_count, size_t alphabet_size, int count,
    datamunge_algorithms_ArithmeticContext context, void* user, size_t num_contexts, int* out);

/** @brief Bits committed (emitted plus pending) after each symbol.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param freq Frequencies.
 *  @param alphabet_size Length of freq.
 *  @param out Receives count values (caller buffer).
 *  @return As datamunge_algorithms_arithmetic_encode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_bits_trace(const int* symbols, size_t count,
                                                                            const uint32_t* freq,
                                                                            size_t alphabet_size, size_t* out);

/** @brief The exact (real-valued) coding interval [low, high) after each symbol.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param freq Frequencies.
 *  @param alphabet_size Length of freq.
 *  @param low Receives count interval starts (caller buffer).
 *  @param high Receives count interval ends (caller buffer).
 *  @return As datamunge_algorithms_arithmetic_encode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_arithmetic_intervals(const int* symbols, size_t count,
                                                                           const uint32_t* freq, size_t alphabet_size,
                                                                           double* low, double* high);

/** @brief Ideal static code length -sum log2(freq[s] / total) in bits.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param freq Frequencies.
 *  @param alphabet_size Length of freq.
 *  @param out Receives the length.
 *  @return As datamunge_algorithms_arithmetic_encode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ideal_code_length(const int* symbols, size_t count,
                                                                        const uint32_t* freq, size_t alphabet_size,
                                                                        double* out);

/** @brief Occurrences of each symbol.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param alphabet_size Alphabet size.
 *  @param out Receives alphabet_size counts (caller buffer, zeroed here).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("symbol_counts: symbol out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symbol_counts(const int* symbols, size_t count,
                                                                    size_t alphabet_size, uint64_t* out);

/** @brief Empirical entropy in bits per symbol (0 when all counts are zero).
 *  @param counts The counts.
 *  @param size Their number.
 *  @return The entropy. */
DATAMUNGE_C_API double datamunge_algorithms_shannon_entropy_bits(const uint64_t* counts, size_t size);

/** @brief Exact adaptive (Laplace) code length in bits: -log2((K-1)! prod c! / (N+K-1)!).
 *  @param counts The counts.
 *  @param size Alphabet size K.
 *  @param out Receives the length.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("adaptive_code_length: empty alphabet"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaptive_code_length(const uint64_t* counts, size_t size,
                                                                           double* out);

/** @brief Stirling approximation of the adaptive code length minus the empirical code length.
 *  @param counts The counts (all positive).
 *  @param size Alphabet size.
 *  @param out Receives the redundancy in bits.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("adaptive_redundancy_approx: empty
 *          alphabet", "adaptive_redundancy_approx: counts must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaptive_redundancy_approx(const uint64_t* counts, size_t size,
                                                                                 double* out);

/** @brief Symbol counts per context.
 *  @param symbols The symbols.
 *  @param count Number of symbols.
 *  @param alphabet_size Alphabet size.
 *  @param context Context selector or NULL.
 *  @param user Passed to @p context.
 *  @param num_contexts Number of contexts.
 *  @param out Receives num_contexts x alphabet_size row-major counts (caller buffer, zeroed here).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("context_counts: need at least one context",
 *          "context_counts: symbol out of range", "arithmetic coding: context C out of range");
 *          or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_context_counts(const int* symbols, size_t count,
                                                                     size_t alphabet_size,
                                                                     datamunge_algorithms_ArithmeticContext context,
                                                                     void* user, size_t num_contexts, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ARITHMETIC_CODING_H */
