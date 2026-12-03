/// @file md5.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/md5.h).
#include <datamunge/algorithms/md5.h>
#include <datamunge/algorithms/md5.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <array>
#include <istream>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

std::array<std::uint32_t, 4> state(const std::uint32_t (&s)[4]) { return {s[0], s[1], s[2], s[3]}; }

MD5Analysis analysis(const datamunge_algorithms_MD5Analysis& a) {
  MD5Analysis out;
  std::copy(std::begin(a.digest), std::end(a.digest), out.digest.begin());
  out.input_bytes        = a.input_bytes;
  out.padded_bytes       = a.padded_bytes;
  out.encoded_bit_length = a.encoded_bit_length;
  out.blocks             = a.blocks;
  out.steps              = a.steps;
  return out;
}

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_MD5Trace t{};
  ~TraceOwner() { datamunge_algorithms_MD5Trace_free(&t); }
};
/// @brief Owns a C avalanche study for the duration of the conversion.
struct AvalancheOwner {
  datamunge_algorithms_MD5Avalanche a{};
  ~AvalancheOwner() { datamunge_algorithms_MD5Avalanche_free(&a); }
};
} // namespace

MD5Digest md5(const std::string& message) {
  MD5Digest out{};
  b::check(datamunge_algorithms_md5(b::text(message), out.data()));
  return out;
}

std::string md5_hex(const std::string& message) {
  char hex[DATAMUNGE_MD5_HEX_SIZE + 1];
  b::check(datamunge_algorithms_md5_hex(b::text(message), hex));
  return hex;
}

std::string md5_stream_hex(std::istream& stream, std::size_t bytes) {
  datamunge_algorithms_MD5Context context;
  datamunge_algorithms_MD5Context_init(&context);
  std::array<char, 65536> buffer;
  for (std::size_t remaining = bytes; remaining > 0;) {
    const auto want = std::min(buffer.size(), remaining);
    if (!stream.read(buffer.data(), static_cast<std::streamsize>(want)))
      throw std::runtime_error("md5: incomplete input stream");
    datamunge_algorithms_MD5Context_update(&context, buffer.data(), want);
    remaining -= want;
  }
  MD5Digest digest{};
  datamunge_algorithms_MD5Context_final(&context, digest.data());
  char hex[DATAMUNGE_MD5_HEX_SIZE + 1];
  datamunge_algorithms_md5_digest_hex(digest.data(), hex);
  return hex;
}

MD5Analysis md5_analyze(const std::string& message) {
  datamunge_algorithms_MD5Analysis a;
  b::check(datamunge_algorithms_md5_analyze(b::text(message), &a));
  return analysis(a);
}

MD5Trace md5_trace(const std::string& message, std::size_t limit) {
  TraceOwner owner;
  b::check(datamunge_algorithms_md5_trace(b::text(message), limit, &owner.t));
  const auto& t = owner.t;
  MD5Trace out;
  out.input.assign(t.input, t.input_size);
  out.padded.assign(t.padded, t.padded_size);
  out.analysis = analysis(t.analysis);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back({s.block, s.index, state(s.before), s.function, s.word_index, s.word, s.constant, s.shift,
                         s.sum, s.rotated, state(s.after)});
  }
  out.blocks.reserve(t.block_count);
  for (std::size_t i = 0; i < t.block_count; ++i) {
    const auto&                   k = t.blocks[i];
    std::array<std::uint32_t, 16> words{};
    std::copy(std::begin(k.words), std::end(k.words), words.begin());
    out.blocks.push_back({k.offset, words, state(k.before), state(k.working_after), state(k.after)});
  }
  out.captured_entries = t.captured_entries;
  return out;
}

unsigned md5_hamming(const MD5Digest& a, const MD5Digest& b) {
  return datamunge_algorithms_md5_hamming(a.data(), b.data());
}

unsigned md5_state_hamming(const std::array<std::uint32_t, 4>& a, const std::array<std::uint32_t, 4>& b) {
  return datamunge_algorithms_md5_state_hamming(a.data(), b.data());
}

MD5Avalanche md5_avalanche(const std::string& message, std::size_t limit) {
  AvalancheOwner owner;
  b::check(datamunge_algorithms_md5_avalanche(b::text(message), limit, &owner.a));
  const auto&  a = owner.a;
  MD5Avalanche out;
  std::copy(std::begin(a.baseline), std::end(a.baseline), out.baseline.begin());
  out.flips.reserve(a.flip_count);
  for (std::size_t i = 0; i < a.flip_count; ++i) out.flips.push_back({a.flips[i].bit, a.flips[i].changed});
  out.mean_changed    = a.mean_changed;
  out.minimum_changed = a.minimum_changed;
  out.maximum_changed = a.maximum_changed;
  return out;
}

std::string md5_demo_message() { return datamunge_algorithms_md5_demo_message(); }

std::vector<std::pair<std::string, std::string>> md5_reference_vectors() {
  std::vector<std::pair<std::string, std::string>> out;
  for (std::size_t i = 0; i < datamunge_algorithms_md5_reference_vector_count(); ++i) {
    const char *message = nullptr, *digest = nullptr;
    b::check(datamunge_algorithms_md5_reference_vector(i, &message, &digest));
    out.emplace_back(message, digest);
  }
  return out;
}

} // namespace datamunge::algorithms
