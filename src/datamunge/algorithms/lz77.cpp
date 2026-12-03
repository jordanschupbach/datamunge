/// @file lz77.cpp
/// @brief C++ wrapper over the C LZ77 encoder/decoder (datamunge/algorithms/lz77.h).
#include <datamunge/algorithms/lz77.h>
#include <datamunge/algorithms/lz77.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C tokens.
std::vector<LZ77Token> tokens_from_c(const datamunge_algorithms_LZ77Token* t, std::size_t n) {
  std::vector<LZ77Token> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({t[i].offset, t[i].length, t[i].next, t[i].literal});
  return out;
}
/// @brief Converts C++ tokens.
std::vector<datamunge_algorithms_LZ77Token> tokens_to_c(const std::vector<LZ77Token>& t) {
  std::vector<datamunge_algorithms_LZ77Token> out;
  out.reserve(t.size());
  for (const auto& x : t)
    out.push_back({x.offset, x.length, x.next, x.literal});
  return out;
}
/// @brief Converts a C encoder analysis.
LZ77EncodeAnalysis from_c(const datamunge_algorithms_LZ77EncodeAnalysis& a) {
  LZ77EncodeAnalysis out;
  out.tokens = tokens_from_c(a.tokens, a.token_count);
  out.work   = {a.work.candidates, a.work.comparisons, a.work.best_updates, a.work.emissions};
  return out;
}
/// @brief Converts a C decoder analysis.
LZ77DecodeAnalysis from_c(const datamunge_algorithms_LZ77DecodeAnalysis& a) {
  LZ77DecodeAnalysis out;
  out.data.assign(a.data ? a.data : "", a.size);
  out.tokens            = a.tokens;
  out.copied            = a.copied;
  out.literals          = a.literals;
  out.overlapping_reads = a.overlapping_reads;
  return out;
}
} // namespace
std::vector<LZ77Token> lz77_encode(const std::string& data, int window, int max_match) {
  return lz77_encode_analyze(data, window, max_match).tokens;
}
LZ77EncodeAnalysis lz77_encode_analyze(const std::string& data, int window, int max_match) {
  struct Owner {
    datamunge_algorithms_LZ77EncodeAnalysis a{};
    ~Owner() { datamunge_algorithms_LZ77EncodeAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lz77_encode_analyze(data.data(), data.size(), window, max_match, &o.a));
  return from_c(o.a);
}
LZ77EncodeTrace
lz77_encode_trace(const std::string& data, int window, int max_match, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_LZ77EncodeTrace t{};
    ~Owner() { datamunge_algorithms_LZ77EncodeTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_lz77_encode_trace(
      data.data(), data.size(), window, max_match, max_entries, &o.t));
  const auto&     c = o.t;
  LZ77EncodeTrace t;
  t.input.assign(c.input, c.input_size);
  t.comparisons.reserve(c.comparison_count);
  for (std::size_t i = 0; i < c.comparison_count; ++i) {
    const auto& x = c.comparisons[i];
    t.comparisons.push_back({x.input, x.candidate, x.length, x.left, x.right, x.equal});
  }
  t.candidates.reserve(c.candidate_count);
  for (std::size_t i = 0; i < c.candidate_count; ++i) {
    const auto& x = c.candidates[i];
    t.candidates.push_back({x.input, x.candidate, x.matched, x.new_best});
  }
  t.emissions.reserve(c.emission_count);
  for (std::size_t i = 0; i < c.emission_count; ++i) {
    const auto& x = c.emissions[i];
    t.emissions.push_back({x.input, x.next, x.token});
  }
  t.analysis         = from_c(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
std::string lz77_decode(const std::vector<LZ77Token>& tokens) {
  return lz77_decode_analyze(tokens, 0).data;
}
LZ77DecodeAnalysis lz77_decode_analyze(
    const std::vector<LZ77Token>& tokens,
    std::size_t                   max_output_bytes) {
  const auto ct = tokens_to_c(tokens);
  struct Owner {
    datamunge_algorithms_LZ77DecodeAnalysis a{};
    ~Owner() { datamunge_algorithms_LZ77DecodeAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lz77_decode_analyze(ct.data(), ct.size(), max_output_bytes, &o.a));
  return from_c(o.a);
}
LZ77DecodeTrace lz77_decode_trace(
    const std::vector<LZ77Token>& tokens,
    std::size_t                   max_output_bytes,
    std::size_t                   max_entries) {
  const auto ct = tokens_to_c(tokens);
  struct Owner {
    datamunge_algorithms_LZ77DecodeTrace t{};
    ~Owner() { datamunge_algorithms_LZ77DecodeTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_lz77_decode_trace(
      ct.data(), ct.size(), max_output_bytes, max_entries, &o.t));
  LZ77DecodeTrace t;
  t.input = tokens_from_c(o.t.input, o.t.input_count);
  t.bytes.reserve(o.t.byte_count);
  for (std::size_t i = 0; i < o.t.byte_count; ++i) {
    const auto& b = o.t.bytes[i];
    t.bytes.push_back({b.token, b.position, b.source, b.value});
  }
  t.analysis         = from_c(o.t.analysis);
  t.captured_entries = o.t.captured_entries;
  return t;
}
std::string lz77_demo_text() {
  return datamunge_algorithms_lz77_demo_text();
}
} // namespace datamunge::algorithms
