/// @file shannon_fano_elias.cpp
/// @brief C++ wrappers over the C Shannon-Fano-Elias API (shannon_fano_elias.h).
#include <datamunge/algorithms/detail/prefix_codec.hpp>
#include <datamunge/algorithms/shannon_fano_elias.h>
#include <datamunge/algorithms/shannon_fano_elias.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>
namespace datamunge::algorithms {
namespace {
using CRun = datamunge_algorithms_SFECodebookRun;
datamunge_algorithms_SFEOptions copt(const SFEOptions& o) {
  return {o.max_symbols, o.max_bits, o.max_nodes, o.max_trace_entries};
}
SFECodebookRun build(const std::vector<std::uint32_t>& f, const SFEOptions& o, bool capture) {
  const auto co = copt(o);
  CRun       c{};
  base::check(
      capture ? datamunge_algorithms_shannon_fano_elias_trace(f.data(), f.size(), &co, &c)
              : datamunge_algorithms_shannon_fano_elias_run(f.data(), f.size(), &co, &c));
  base::Handle<CRun, datamunge_algorithms_SFECodebookRun_free> owned(&c);
  SFECodebookRun out;
  out.codebook.resize(c.symbol_count);
  for (std::size_t s = 0; s < c.symbol_count; ++s)
    out.codebook[s].assign(c.codebook_bits + c.codebook_offsets[s], c.codebook_bits + c.codebook_offsets[s + 1]);
  out.total        = c.total;
  out.entropy      = c.entropy;
  out.average_bits = c.average_bits;
  out.emitted_bits = c.emitted_bits;
  out.words.reserve(c.word_count);
  for (std::size_t i = 0; i < c.word_count; ++i) {
    const auto& w = c.words[i];
    out.words.push_back({w.symbol, w.frequency, w.cumulative, w.length, std::vector<bool>(w.bits, w.bits + w.length)});
  }
  return out;
}
SFECodecRun project(datamunge_algorithms_PrefixCodecResult& c) {
  auto r = prefix_detail::project(c);
  return {std::move(r.bits), std::move(r.symbols), r.bit_visits, r.nodes, std::move(r.spans)};
}
SFECodecRun encode(const std::vector<int>& s, const std::vector<std::uint32_t>& f, const SFEOptions& o, bool capture) {
  const auto                             co = copt(o);
  datamunge_algorithms_PrefixCodecResult c{};
  base::check(datamunge_algorithms_shannon_fano_elias_encode(
      s.data(), s.size(), f.data(), f.size(), &co, capture ? 1 : 0, &c));
  return project(c);
}
SFECodecRun decode(
    const std::vector<bool>&          b,
    const std::vector<std::uint32_t>& f,
    std::size_t                       n,
    const SFEOptions&                 o,
    bool                              capture) {
  const auto                             co = copt(o);
  std::vector<unsigned char>             payload(b.begin(), b.end());
  datamunge_algorithms_PrefixCodecResult c{};
  base::check(datamunge_algorithms_shannon_fano_elias_decode(
      payload.data(), payload.size(), f.data(), f.size(), n, &co, capture ? 1 : 0, &c));
  return project(c);
}
} // namespace
SFECodebookRun shannon_fano_elias_run(const std::vector<std::uint32_t>& f, const SFEOptions& o) {
  return build(f, o, false);
}
SFECodebookRun shannon_fano_elias_trace(const std::vector<std::uint32_t>& f, const SFEOptions& o) {
  return build(f, o, true);
}
SFECodecRun shannon_fano_elias_encode_run(
    const std::vector<int>&           s,
    const std::vector<std::uint32_t>& f,
    const SFEOptions&                 o) {
  return encode(s, f, o, false);
}
SFECodecRun shannon_fano_elias_encode_trace(
    const std::vector<int>&           s,
    const std::vector<std::uint32_t>& f,
    const SFEOptions&                 o) {
  return encode(s, f, o, true);
}
SFECodecRun shannon_fano_elias_decode_run(
    const std::vector<bool>&          b,
    const std::vector<std::uint32_t>& f,
    std::size_t                       n,
    const SFEOptions&                 o) {
  return decode(b, f, n, o, false);
}
SFECodecRun shannon_fano_elias_decode_trace(
    const std::vector<bool>&          b,
    const std::vector<std::uint32_t>& f,
    std::size_t                       n,
    const SFEOptions&                 o) {
  return decode(b, f, n, o, true);
}
std::vector<std::vector<bool>> shannon_fano_elias_codebook(const std::vector<std::uint32_t>& f) {
  return shannon_fano_elias_run(f).codebook;
}
std::vector<bool> shannon_fano_elias_encode(
    const std::vector<int>&           s,
    const std::vector<std::uint32_t>& f) {
  return shannon_fano_elias_encode_run(s, f).bits;
}
std::vector<int>
shannon_fano_elias_decode(const std::vector<bool>& b, const std::vector<std::uint32_t>& f, int n) {
  if (n < 0)
    throw std::invalid_argument("SFE: negative decoded count");
  return shannon_fano_elias_decode_run(b, f, static_cast<std::size_t>(n)).symbols;
}
} // namespace datamunge::algorithms
