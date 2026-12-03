/** @file shannon_fano_elias.h
 *  @brief Shannon-Fano-Elias codebooks from exact integer midpoints, with shared prefix-code
 *         encoding and decoding.
 *
 *  Symbol s with frequency f and preceding total F gets the first ceil(log2(T/f)) + 1 binary
 *  digits of (F + f/2)/T, computed by exact integer long division. Codebooks use the flat form
 *  of detail/prefix_codec.h; codec results are datamunge_algorithms_PrefixCodecResult.
 *
 *  C++: datamunge/algorithms/shannon_fano_elias.hpp wraps this API (datamunge::algorithms::shannon_fano_elias_*).
 *
 *  Reference: Cover and Thomas (2006), Elements of Information Theory, 2nd ed., section 5.9.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHANNON_FANO_ELIAS_H
#define DATAMUNGE_ALGORITHMS_SHANNON_FANO_ELIAS_H

#include <datamunge/algorithms/detail/prefix_codec.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Policies (C++ SFEOptions; defaults 1000000, 10000000, 1000000, 1000000; zero disables each). */
typedef struct datamunge_algorithms_SFEOptions {
  size_t max_symbols;       /**< Alphabet or source/decoded symbol count. */
  size_t max_bits;          /**< Sum of codeword lengths or payload length. */
  size_t max_nodes;         /**< Codec trie nodes. */
  size_t max_trace_entries; /**< Construction-word or emitted-word records. */
} datamunge_algorithms_SFEOptions;

/** @brief One constructed word. */
typedef struct datamunge_algorithms_SFEWord {
  size_t symbol;       /**< Alphabet index. */
  uint64_t frequency;  /**< Positive frequency. */
  uint64_t cumulative; /**< Preceding total. */
  size_t length;       /**< Word length. */
  const unsigned char* bits; /**< Word bits (0/1), pointing into the run's codebook. */
} datamunge_algorithms_SFEWord;

/** @brief Codebook and statistics. Release with datamunge_algorithms_SFECodebookRun_free(). */
typedef struct datamunge_algorithms_SFECodebookRun {
  unsigned char* codebook_bits; /**< Concatenated word bits (0/1) in symbol order. */
  size_t* codebook_offsets;     /**< symbol_count + 1 offsets; empty words are inactive. */
  size_t symbol_count;          /**< Alphabet size. */
  uint64_t total;               /**< Frequency sum. */
  double entropy;               /**< Empirical base-2 entropy per symbol. */
  double average_bits;          /**< Frequency-weighted word length. */
  size_t emitted_bits;          /**< Generated codeword bits. */
  datamunge_algorithms_SFEWord* words; /**< Word records (trace only). */
  size_t word_count;            /**< Number of word records. */
} datamunge_algorithms_SFECodebookRun;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_algorithms_SFEOptions datamunge_algorithms_sfe_default_options(void);

/** @brief Builds the codebook for @p count frequencies (no word records).
 *  @param options NULL for the defaults.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an all-zero nonempty model, DATAMUNGE_LENGTH_ERROR for a policy,
 *          total overflow or an alphabet beyond INT_MAX, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_elias_run(
    const uint32_t* freq, size_t count, const datamunge_algorithms_SFEOptions* options,
    datamunge_algorithms_SFECodebookRun* out);

/** @brief As datamunge_algorithms_shannon_fano_elias_run() with word records. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_elias_trace(
    const uint32_t* freq, size_t count, const datamunge_algorithms_SFEOptions* options,
    datamunge_algorithms_SFECodebookRun* out);

/** @brief Releases every owned member of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_SFECodebookRun_free(datamunge_algorithms_SFECodebookRun* run);

/** @brief Encodes @p symbols with the codebook of @p freq.
 *  @param capture Nonzero to record word spans.
 *  @return Construction errors, then the errors of datamunge_algorithms_prefix_codec_encode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_elias_encode(
    const int* symbols, size_t symbol_count, const uint32_t* freq, size_t freq_count,
    const datamunge_algorithms_SFEOptions* options, int capture, datamunge_algorithms_PrefixCodecResult* out);

/** @brief Decodes exactly @p count words from @p bits (0/1 bytes) with the codebook of @p freq.
 *  @param capture Nonzero to record word spans.
 *  @return Construction errors, then the errors of datamunge_algorithms_prefix_codec_decode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_elias_decode(
    const unsigned char* bits, size_t bit_count, const uint32_t* freq, size_t freq_count, size_t count,
    const datamunge_algorithms_SFEOptions* options, int capture, datamunge_algorithms_PrefixCodecResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHANNON_FANO_ELIAS_H */
