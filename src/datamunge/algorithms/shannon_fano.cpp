/// @file shannon_fano.cpp
/// @brief C++ wrappers over the C Shannon-Fano API (shannon_fano.h).
#include <array>
#include <datamunge/algorithms/shannon_fano.h>
#include <datamunge/algorithms/shannon_fano.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>
namespace datamunge::algorithms {
namespace {
using CCode = datamunge_algorithms_ShannonFanoCode;
using CRun  = datamunge_algorithms_ShannonFanoRun;
using CCodec = datamunge_algorithms_ShannonFanoCodecRun;
datamunge_algorithms_ShannonFanoOptions copt(const ShannonFanoOptions& o) {
  return {o.max_bytes, o.max_bits, o.max_nodes, o.max_split_comparisons, o.max_trace_entries};
}
/// @brief Borrowed flat C view of a C++ code (owns only the concatenated characters).
struct FlatCode {
  CCode       c{};
  std::string chars;
  explicit FlatCode(const ShannonFanoCode& code) {
    std::array<const std::string*, 256> words{};
    for (const auto& [symbol, word] : code.codes)
      words[static_cast<unsigned char>(symbol)] = &word;
    c.offsets[0] = 0;
    for (std::size_t s = 0; s < 256; ++s) {
      if (words[s]) {
        c.present[s] = 1;
        chars += *words[s];
      }
      c.offsets[s + 1] = chars.size();
    }
    c.chars = chars.data();
  }
};
ShannonFanoRun build(const std::string& t, const ShannonFanoOptions& o, bool capture) {
  const auto co = copt(o);
  CRun       c{};
  base::check(
      capture ? datamunge_algorithms_shannon_fano_build_trace(t.data(), t.size(), &co, &c)
              : datamunge_algorithms_shannon_fano_build_run(t.data(), t.size(), &co, &c));
  base::Handle<CRun, datamunge_algorithms_ShannonFanoRun_free> owned(&c);
  ShannonFanoRun out;
  // Insert in the producer's sorted order, as the original map was populated.
  for (std::size_t i = 0; i < c.symbol_count; ++i) {
    const auto s = c.symbol_order[i];
    out.code.codes[static_cast<char>(static_cast<unsigned char>(s))] =
        std::string(c.code.chars + c.code.offsets[s], c.code.offsets[s + 1] - c.code.offsets[s]);
  }
  for (std::size_t s = 0; s < 256; ++s)
    out.frequencies[s] = c.frequencies[s];
  out.weighted_bits     = c.weighted_bits;
  out.entropy           = c.entropy;
  out.average_bits      = c.average_bits;
  out.split_comparisons = c.split_comparisons;
  out.code_bit_appends  = c.code_bit_appends;
  out.sorted_symbols.reserve(c.sorted_count);
  out.sorted_frequencies.reserve(c.sorted_count);
  for (std::size_t i = 0; i < c.sorted_count; ++i) {
    out.sorted_symbols.push_back(c.symbol_order[i]);
    out.sorted_frequencies.push_back(c.frequencies[c.symbol_order[i]]);
  }
  out.splits.reserve(c.split_count);
  for (std::size_t i = 0; i < c.split_count; ++i) {
    const auto& s = c.splits[i];
    out.splits.push_back({s.begin, s.end, s.middle, s.left, s.right, s.imbalance});
  }
  return out;
}
ShannonFanoCodecRun project(CCodec& c) {
  base::Handle<CCodec, datamunge_algorithms_ShannonFanoCodecRun_free> owned(&c);
  ShannonFanoCodecRun out;
  if (c.bits)
    out.bits.assign(c.bits, c.bit_count);
  if (c.text)
    out.text.assign(c.text, c.text_size);
  out.bit_visits = c.bit_visits;
  out.trie_nodes = c.trie_nodes;
  out.words.reserve(c.word_count);
  for (std::size_t i = 0; i < c.word_count; ++i)
    out.words.push_back({c.words[i].symbol, c.words[i].begin, c.words[i].end});
  return out;
}
ShannonFanoCodecRun
encode(const ShannonFanoCode& code, const std::string& t, const ShannonFanoOptions& o, bool capture) {
  const auto     co = copt(o);
  const FlatCode flat(code);
  CCodec         c{};
  base::check(
      datamunge_algorithms_shannon_fano_encode_run(&flat.c, t.data(), t.size(), &co, capture ? 1 : 0, &c));
  return project(c);
}
ShannonFanoCodecRun decode(
    const ShannonFanoCode&    code,
    const std::string&        b,
    std::size_t               n,
    const ShannonFanoOptions& o,
    bool                      capture) {
  const auto     co = copt(o);
  const FlatCode flat(code);
  CCodec         c{};
  base::check(
      datamunge_algorithms_shannon_fano_decode_run(&flat.c, b.data(), b.size(), n, &co, capture ? 1 : 0, &c));
  return project(c);
}
} // namespace
ShannonFanoRun shannon_fano_build_run(const std::string& t, const ShannonFanoOptions& o) {
  return build(t, o, false);
}
ShannonFanoRun shannon_fano_build_trace(const std::string& t, const ShannonFanoOptions& o) {
  return build(t, o, true);
}
ShannonFanoCodecRun shannon_fano_encode_run(
    const ShannonFanoCode&    c,
    const std::string&        t,
    const ShannonFanoOptions& o) {
  return encode(c, t, o, false);
}
ShannonFanoCodecRun shannon_fano_encode_trace(
    const ShannonFanoCode&    c,
    const std::string&        t,
    const ShannonFanoOptions& o) {
  return encode(c, t, o, true);
}
ShannonFanoCodecRun shannon_fano_decode_run(
    const ShannonFanoCode&    c,
    const std::string&        b,
    std::size_t               n,
    const ShannonFanoOptions& o) {
  return decode(c, b, n, o, false);
}
ShannonFanoCodecRun shannon_fano_decode_trace(
    const ShannonFanoCode&    c,
    const std::string&        b,
    std::size_t               n,
    const ShannonFanoOptions& o) {
  return decode(c, b, n, o, true);
}
ShannonFanoCode shannon_fano_build(const std::string& t) {
  return shannon_fano_build_run(t).code;
}
std::string shannon_fano_encode(const ShannonFanoCode& c, const std::string& t) {
  return shannon_fano_encode_run(c, t).bits;
}
double shannon_fano_average_bits(const ShannonFanoCode& c, const std::string& t) {
  const FlatCode flat(c);
  double         out = 0;
  base::check(datamunge_algorithms_shannon_fano_average_bits(&flat.c, t.data(), t.size(), &out));
  return out;
}
std::string shannon_fano_example_text() {
  return datamunge_algorithms_shannon_fano_example_text();
}
std::string shannon_fano_frequency_text(const std::vector<std::size_t>& counts, std::size_t cap) {
  char*       out  = nullptr;
  std::size_t size = 0;
  base::check(datamunge_algorithms_shannon_fano_frequency_text(counts.data(), counts.size(), cap, &out, &size));
  base::CBuffer<char> owned(out);
  return std::string(out, size);
}
} // namespace datamunge::algorithms
