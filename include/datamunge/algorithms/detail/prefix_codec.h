/** @file prefix_codec.h
 *  @brief Shared checked trie and word-emission kernels for static binary prefix codes (used by
 *         the Shannon-Fano family).
 *
 *  A codebook is given in compressed form: the bits (0/1 bytes) of every word concatenated in
 *  symbol order, with word s occupying word_bits[word_offsets[s], word_offsets[s + 1]). An empty
 *  word marks an inactive symbol. All caps are zero for unlimited.
 *
 *  C++: datamunge/algorithms/detail/prefix_codec.hpp (prefix_detail) wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_DETAIL_PREFIX_CODEC_H
#define DATAMUNGE_ALGORITHMS_DETAIL_PREFIX_CODEC_H

#include <datamunge/algorithms/prefix_code_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Missing child or symbol marker. */
#define DATAMUNGE_ALGORITHMS_PREFIX_MISSING ((size_t)-1)

/** @brief Trie node. */
typedef struct datamunge_algorithms_PrefixNode {
  size_t child[2]; /**< Zero and one child indices, or the missing marker. */
  size_t symbol;   /**< Leaf symbol, or the missing marker. */
} datamunge_algorithms_PrefixNode;

/** @brief Encoding or decoding result. Release with datamunge_algorithms_PrefixCodecResult_free(). */
typedef struct datamunge_algorithms_PrefixCodecResult {
  unsigned char* bits;                        /**< Encoded bits as 0/1 bytes (encoding only). */
  size_t bit_count;                           /**< Number of encoded bits. */
  int* symbols;                               /**< Decoded symbols (decoding only). */
  size_t symbol_count;                        /**< Number of decoded symbols. */
  datamunge_algorithms_PrefixWordSpan* spans; /**< Word spans (when captured). */
  size_t span_count;                          /**< Number of spans. */
  size_t bit_visits;                          /**< Bits copied or traversed. */
  size_t nodes;                               /**< Trie size. */
} datamunge_algorithms_PrefixCodecResult;

/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_PrefixCodecResult_free(datamunge_algorithms_PrefixCodecResult* r);

/** @brief Admits @p count more units after @p used under @p cap.
 *  @param used Units already admitted.
 *  @param count Further units.
 *  @param cap Bound, or zero for none.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR "prefix codec: capacity/policy". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prefix_codec_admit(size_t used, size_t count, size_t cap);

/** @brief Validates a prefix-free codebook and builds its trie (root 0, also for an empty code).
 *  @param word_bits Concatenated word bits (0/1).
 *  @param word_offsets symbol_count + 1 nondecreasing offsets into word_bits.
 *  @param symbol_count Number of symbols.
 *  @param max_nodes Node cap.
 *  @param max_bits Cap on the total codeword length.
 *  @param nodes Receives the library-allocated nodes; release with datamunge_free().
 *  @param node_count Receives the number of nodes.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a prefix conflict or duplicate word;
 *          DATAMUNGE_LENGTH_ERROR for a cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prefix_codec_tree(const unsigned char* word_bits,
                                                                        const size_t* word_offsets,
                                                                        size_t symbol_count, size_t max_nodes,
                                                                        size_t max_bits,
                                                                        datamunge_algorithms_PrefixNode** nodes,
                                                                        size_t* node_count);

/** @brief Encodes source symbols with the codebook.
 *  @param word_bits Concatenated word bits.
 *  @param word_offsets symbol_count + 1 offsets.
 *  @param symbol_count Number of codebook symbols.
 *  @param symbols Source symbols; may be NULL when count is 0.
 *  @param count Number of source symbols.
 *  @param max_bits Codebook and payload bit cap.
 *  @param max_symbols Source symbol cap.
 *  @param max_nodes Trie cap.
 *  @param capture Nonzero to record word spans.
 *  @param max_trace Span cap when capturing.
 *  @param out Receives the result; release with datamunge_algorithms_PrefixCodecResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an absent source symbol or bad codebook;
 *          DATAMUNGE_LENGTH_ERROR for a cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prefix_codec_encode(
    const unsigned char* word_bits, const size_t* word_offsets, size_t symbol_count, const int* symbols,
    size_t count, size_t max_bits, size_t max_symbols, size_t max_nodes, int capture, size_t max_trace,
    datamunge_algorithms_PrefixCodecResult* out);

/** @brief Decodes exactly @p count complete words from the whole payload.
 *  @param word_bits Concatenated word bits.
 *  @param word_offsets symbol_count + 1 offsets.
 *  @param symbol_count Number of codebook symbols.
 *  @param bits Payload bits (0/1); may be NULL when bit_count is 0.
 *  @param bit_count Number of payload bits.
 *  @param count Required number of decoded symbols.
 *  @param max_bits Codebook and payload bit cap.
 *  @param max_symbols Decoded symbol cap.
 *  @param max_nodes Trie cap.
 *  @param capture Nonzero to record word spans.
 *  @param max_trace Span cap when capturing.
 *  @param out Receives the result; release with datamunge_algorithms_PrefixCodecResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an absent branch, extra or truncated payload;
 *          DATAMUNGE_LENGTH_ERROR for a cap or symbol beyond int; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prefix_codec_decode(
    const unsigned char* word_bits, const size_t* word_offsets, size_t symbol_count, const unsigned char* bits,
    size_t bit_count, size_t count, size_t max_bits, size_t max_symbols, size_t max_nodes, int capture,
    size_t max_trace, datamunge_algorithms_PrefixCodecResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DETAIL_PREFIX_CODEC_H */
