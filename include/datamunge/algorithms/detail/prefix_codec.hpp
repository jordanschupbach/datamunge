#pragma once
/// @file prefix_codec.hpp
/// @brief Private shared checked trie and actual word-emission producers for static prefix codes.
#include <array>
#include <datamunge/algorithms/detail/prefix_codec.h>
#include <datamunge/algorithms/prefix_code_types.hpp>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <stdexcept>
#include <vector>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms::prefix_detail {
/// @brief Missing child or symbol marker.
inline constexpr std::size_t missing = std::numeric_limits<std::size_t>::max();
/// @brief Owned trie node with optional emitted symbol.
struct Node {
  std::array<std::size_t, 2> child{missing, missing}; ///< Actual zero and one child addresses.
  std::size_t                symbol{missing};         ///< Actual leaf symbol or missing.
};
/// @brief Checked incremental size admission.
/// @param used Existing units.
/// @param count Next units.
/// @param cap Zero or bound.
inline void admit(std::size_t used, std::size_t count, std::size_t cap) {
  base::check(datamunge_algorithms_prefix_codec_admit(used, count, cap));
}
/// @brief Codebook flattened for the C kernels: concatenated 0/1 bits and symbol offsets.
struct FlatBook {
  std::vector<unsigned char> bits;    ///< Word bits in symbol order.
  std::vector<std::size_t>   offsets; ///< words.size()+1 offsets into bits.
};
/// @brief Flatten borrowed codewords for the C kernels.
/// @param words Borrowed codewords.
/// @return Owned flattened codebook.
inline FlatBook flatten(const std::vector<std::vector<bool>>& words) {
  FlatBook book;
  book.offsets.reserve(words.size() + 1);
  book.offsets.push_back(0);
  for (const auto& word : words) {
    book.bits.insert(book.bits.end(), word.begin(), word.end());
    book.offsets.push_back(book.bits.size());
  }
  return book;
}
/// @brief Validate all nonempty words as a prefix-free code and build its actual trie.
/// @param words Borrowed codewords; empty means inactive symbol.
/// @param max_nodes Complete actual node cap.
/// @param max_bits Complete sum of codeword-length cap.
/// @return Owned validated trie, root at zero even for an empty code.
inline std::vector<Node>
tree(const std::vector<std::vector<bool>>& words, std::size_t max_nodes, std::size_t max_bits) {
  const auto                      book  = flatten(words);
  datamunge_algorithms_PrefixNode* c     = nullptr;
  std::size_t                     count = 0;
  base::check(datamunge_algorithms_prefix_codec_tree(
      book.bits.data(), book.offsets.data(), words.size(), max_nodes, max_bits, &c, &count));
  base::CBuffer<datamunge_algorithms_PrefixNode> hold(c);
  std::vector<Node> nodes(count);
  for (std::size_t i = 0; i < count; ++i)
    nodes[i] = {{c[i].child[0], c[i].child[1]}, c[i].symbol};
  return nodes;
}
/// @brief Owned actual payload and emitted-word records from one static codec pass.
struct Result {
  std::vector<bool>           bits;         ///< Actual encoded bits, encoding only.
  std::vector<int>            symbols;      ///< Actual decoded symbols, decoding only.
  std::vector<PrefixWordSpan> spans;        ///< Actual optional complete-word spans.
  std::size_t                 bit_visits{}; ///< Actual copied or traversed bit count.
  std::size_t                 nodes{};      ///< Actual validated decoding trie size.
};
/// @brief Convert and release one C codec result.
/// @param c Owned C result, released here.
/// @return Owned C++ result.
inline Result project(datamunge_algorithms_PrefixCodecResult& c) {
  struct Guard {
    datamunge_algorithms_PrefixCodecResult* p;
    ~Guard() { datamunge_algorithms_PrefixCodecResult_free(p); }
  } guard{&c};
  Result out;
  out.bits.assign(c.bits, c.bits + c.bit_count);
  if (c.symbol_count)
    out.symbols.assign(c.symbols, c.symbols + c.symbol_count);
  out.spans.reserve(c.span_count);
  for (std::size_t i = 0; i < c.span_count; ++i)
    out.spans.push_back({c.spans[i].symbol, c.spans[i].begin, c.spans[i].end});
  out.bit_visits = c.bit_visits;
  out.nodes      = c.nodes;
  return out;
}
/// @brief Validate complete geometry and encode actual source symbols once.
/// @param words Borrowed prefix codewords.
/// @param symbols Borrowed source ids.
/// @param max_bits Complete codebook/payload bit cap.
/// @param max_symbols Complete source symbol cap.
/// @param max_nodes Complete trie cap.
/// @param capture Retain actual emitted spans.
/// @param max_trace Actual emitted-word record cap.
/// @return Owned actual encoding/work/spans.
inline Result encode(
    const std::vector<std::vector<bool>>& words,
    const std::vector<int>&               symbols,
    std::size_t                           max_bits,
    std::size_t                           max_symbols,
    std::size_t                           max_nodes,
    bool                                  capture,
    std::size_t                           max_trace) {
  const auto                             book = flatten(words);
  datamunge_algorithms_PrefixCodecResult c{};
  base::check(datamunge_algorithms_prefix_codec_encode(
      book.bits.data(), book.offsets.data(), words.size(), symbols.data(), symbols.size(), max_bits,
      max_symbols, max_nodes, capture ? 1 : 0, max_trace, &c));
  return project(c);
}
/// @brief Traverse the complete actual bit stream and require exactly the requested number of complete words.
/// @param words Borrowed prefix codewords.
/// @param bits Borrowed complete payload, no ignored tail.
/// @param count Required complete decoded symbols.
/// @param max_bits Complete codebook/payload bit cap.
/// @param max_symbols Complete decoded symbol cap.
/// @param max_nodes Complete trie cap.
/// @param capture Retain actual emitted spans.
/// @param max_trace Actual emitted-word record cap.
/// @return Owned actual decoded symbols/work/spans.
inline Result decode(
    const std::vector<std::vector<bool>>& words,
    const std::vector<bool>&              bits,
    std::size_t                           count,
    std::size_t                           max_bits,
    std::size_t                           max_symbols,
    std::size_t                           max_nodes,
    bool                                  capture,
    std::size_t                           max_trace) {
  const auto                 book = flatten(words);
  std::vector<unsigned char> payload(bits.begin(), bits.end());
  datamunge_algorithms_PrefixCodecResult c{};
  base::check(datamunge_algorithms_prefix_codec_decode(
      book.bits.data(), book.offsets.data(), words.size(), payload.data(), payload.size(), count,
      max_bits, max_symbols, max_nodes, capture ? 1 : 0, max_trace, &c));
  return project(c);
}
} // namespace datamunge::algorithms::prefix_detail
