/// @file salsa20.cpp
/// @brief C++ wrappers over the C Salsa20/20 core and checked stream/block producers (salsa20.h).
#include <datamunge/algorithms/salsa20.h>
#include <datamunge/algorithms/salsa20.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <iterator>
/// @brief Canonical Salsa20 conformance implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C stream and convert the owned result.
Salsa20StreamRun stream(
    const std::array<std::uint8_t, 32>& key,
    std::uint64_t                       counter,
    const std::array<std::uint8_t, 8>&  nonce,
    const std::string&                  data,
    const Salsa20Options&               o,
    bool                                capture) {
  datamunge_algorithms_Salsa20StreamRun c{};
  base::check(datamunge_algorithms_salsa20_stream(
      key.data(), counter, nonce.data(), base::text(data), {o.max_bytes, o.max_trace_entries}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_Salsa20StreamRun* r;
    ~Free() { datamunge_algorithms_Salsa20StreamRun_free(r); }
  } guard{&c};
  Salsa20StreamRun out;
  out.output.assign(c.output, c.output_size);
  out.block_calls = c.block_calls;
  out.byte_xors   = c.byte_xors;
  if (capture) {
    out.blocks.reserve(c.blocks_size);
    for (std::size_t i = 0; i < c.blocks_size; ++i) {
      Salsa20BlockRecord r{c.blocks[i].counter, c.blocks[i].offset, c.blocks[i].used, {}};
      std::copy(std::begin(c.blocks[i].keystream), std::end(c.blocks[i].keystream), r.keystream.begin());
      out.blocks.push_back(r);
    }
  }
  return out;
}
} // namespace
std::array<std::uint8_t, 64> salsa20_core(const std::array<std::uint8_t, 64>& in) {
  std::array<std::uint8_t, 64> out{};
  datamunge_algorithms_salsa20_core(in.data(), out.data());
  return out;
}
Salsa20CoreTrace salsa20_core_trace(const std::array<std::uint8_t, 64>& in, std::size_t cap) {
  datamunge_algorithms_Salsa20CoreTrace c;
  base::check(datamunge_algorithms_salsa20_core_trace(in.data(), cap, &c));
  Salsa20CoreTrace out;
  std::copy(std::begin(c.initial), std::end(c.initial), out.initial.begin());
  std::copy(std::begin(c.mixed), std::end(c.mixed), out.mixed.begin());
  std::copy(std::begin(c.output_words), std::end(c.output_words), out.output_words.begin());
  std::copy(std::begin(c.bytes), std::end(c.bytes), out.bytes.begin());
  out.quarters.reserve(80);
  for (const auto& q : c.quarters) {
    Salsa20Quarter e;
    e.round   = q.round;
    e.quarter = q.quarter;
    std::copy(std::begin(q.indices), std::end(q.indices), e.indices.begin());
    std::copy(std::begin(q.before), std::end(q.before), e.before.begin());
    std::copy(std::begin(q.after), std::end(q.after), e.after.begin());
    out.quarters.push_back(e);
  }
  return out;
}
std::array<std::uint8_t, 64> salsa20_block(
    const std::array<std::uint8_t, 32>& key,
    std::uint64_t                       counter,
    const std::array<std::uint8_t, 8>&  nonce) {
  std::array<std::uint8_t, 64> out{};
  datamunge_algorithms_salsa20_block(key.data(), counter, nonce.data(), out.data());
  return out;
}
Salsa20StreamRun salsa20_stream_run(
    const std::array<std::uint8_t, 32>& k,
    std::uint64_t                       c,
    const std::array<std::uint8_t, 8>&  n,
    const std::string&                  d,
    const Salsa20Options&               o) {
  return stream(k, c, n, d, o, false);
}
Salsa20StreamRun salsa20_stream_trace(
    const std::array<std::uint8_t, 32>& k,
    std::uint64_t                       c,
    const std::array<std::uint8_t, 8>&  n,
    const std::string&                  d,
    const Salsa20Options&               o) {
  return stream(k, c, n, d, o, true);
}
std::string salsa20_encrypt(
    const std::array<std::uint8_t, 32>& k,
    std::uint64_t                       c,
    const std::array<std::uint8_t, 8>&  n,
    const std::string&                  d) {
  return stream(k, c, n, d, {}, false).output;
}
Salsa20ByteStudy salsa20_byte_study(
    const std::array<std::uint8_t, 32>& key,
    const std::array<std::uint8_t, 8>&  nonce,
    std::uint64_t                       counter,
    std::size_t                         blocks,
    std::size_t                         max_bytes) {
  datamunge_algorithms_Salsa20ByteStudy c;
  base::check(datamunge_algorithms_salsa20_byte_study(key.data(), nonce.data(), counter, blocks, max_bytes, &c));
  Salsa20ByteStudy out;
  std::copy(std::begin(c.counts), std::end(c.counts), out.counts.begin());
  std::copy(std::begin(c.groups), std::end(c.groups), out.groups.begin());
  out.blocks = c.blocks;
  out.bytes  = c.bytes;
  return out;
}
Salsa20Example salsa20_example() {
  Salsa20Example out;
  datamunge_algorithms_salsa20_example_core(out.input.data(), out.expected.data());
  for (std::size_t i = 0; i < 32; ++i)
    out.key[i] = static_cast<std::uint8_t>(i * 7 + 1);
  out.nonce     = {1, 2, 3, 4, 5, 6, 7, 8};
  out.plaintext = "Salsa20 stream cipher round-trip over multiple 64-byte blocks!!";
  return out;
}
} // namespace datamunge::algorithms
