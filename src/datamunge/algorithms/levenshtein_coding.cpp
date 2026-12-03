/// @file levenshtein_coding.cpp
/// @brief C++ API over the C Levenshtein-code kernels (datamunge/algorithms/levenshtein_coding.h).
#include <datamunge/algorithms/levenshtein_coding.h>
#include <datamunge/algorithms/levenshtein_coding.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Owns a C trace.
struct TraceOwner {
  datamunge_algorithms_LevenshteinCodingTrace* p; ///< The trace.
  ~TraceOwner() { datamunge_algorithms_LevenshteinCodingTrace_free(p); }
};
/// @brief Packs bits as 0/1 bytes.
/// @param bits The bits.
/// @return The bytes.
std::vector<std::uint8_t> pack(const std::vector<bool>& bits) {
  return std::vector<std::uint8_t>(bits.begin(), bits.end());
}
/// @brief Converts a C trace.
/// @param t The C trace.
/// @return The C++ trace.
LevenshteinCodingTrace convert(const datamunge_algorithms_LevenshteinCodingTrace& t) {
  LevenshteinCodingTrace out;
  out.bits.assign(t.bits, t.bits + t.bit_count);
  out.values.assign(t.values, t.values + t.value_count);
  out.words.reserve(t.word_count);
  for (std::size_t i = 0; i < t.word_count; ++i) {
    const auto&         w = t.words[i];
    LevenshteinCodeword word;
    word.value      = w.value;
    word.begin      = w.begin;
    word.end        = w.end;
    word.unary_ones = w.unary_ones;
    for (std::size_t k = 0; k < w.block_count; ++k) {
      const auto& b = t.blocks[w.block_offset + k];
      word.blocks.push_back({b.begin, b.width, b.value});
    }
    out.words.push_back(std::move(word));
  }
  out.work             = {t.work.values, t.work.unary_bits, t.work.payload_bits, t.work.bit_visits};
  out.consumed_bits    = t.consumed_bits;
  out.decoding         = t.decoding;
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace
void levenshtein_encode_value(std::uint64_t n, std::vector<bool>& out) {
  auto word = levenshtein_encode({n});
  if (word.size() > out.max_size() - out.size())
    throw std::length_error("Levenshtein append geometry");
  out.insert(out.end(), word.begin(), word.end());
}
std::vector<bool> levenshtein_encode(const std::vector<std::uint64_t>& values) {
  std::uint8_t* bits  = nullptr;
  std::size_t   count = 0;
  base::check(datamunge_algorithms_levenshtein_encode(values.data(), values.size(), &bits, &count));
  base::CBuffer<std::uint8_t> owner(bits);
  return std::vector<bool>(bits, bits + count);
}
std::vector<std::uint64_t> levenshtein_decode(const std::vector<bool>& bits, int count) {
  const auto                 packed = pack(bits);
  std::vector<std::uint64_t> values(count >= 0 && static_cast<std::size_t>(count) <= bits.size() ? count : 0);
  base::check(datamunge_algorithms_levenshtein_decode(packed.data(), packed.size(), count, values.data()));
  return values;
}
LevenshteinCodingTrace levenshtein_encode_trace(
    const std::vector<std::uint64_t>& values,
    std::size_t                       max_entries) {
  datamunge_algorithms_LevenshteinCodingTrace t{};
  base::check(datamunge_algorithms_levenshtein_encode_trace(values.data(), values.size(), max_entries, &t));
  TraceOwner owner{&t};
  return convert(t);
}
LevenshteinCodingTrace
levenshtein_decode_trace(const std::vector<bool>& bits, int count, std::size_t max_entries) {
  const auto                                  packed = pack(bits);
  datamunge_algorithms_LevenshteinCodingTrace t{};
  base::check(
      datamunge_algorithms_levenshtein_decode_trace(packed.data(), packed.size(), count, max_entries, &t));
  TraceOwner owner{&t};
  return convert(t);
}
} // namespace datamunge::algorithms
