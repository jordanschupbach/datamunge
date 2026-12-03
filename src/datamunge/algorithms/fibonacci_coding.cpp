/// @file fibonacci_coding.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/fibonacci_coding.h).
#include <datamunge/algorithms/fibonacci_coding.h>
#include <datamunge/algorithms/fibonacci_coding.hpp>
#include <datamunge/base/bridge.hpp>

#include <limits>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

FibonacciWork convert(const datamunge_algorithms_FibonacciWork& w) {
  FibonacciWork out;
  out.values          = w.values;
  out.payload_bits    = w.payload_bits;
  out.terminator_bits = w.terminator_bits;
  out.bit_visits      = w.bit_visits;
  return out;
}

std::vector<bool> bools(const std::uint8_t* bits, std::size_t n) { return std::vector<bool>(bits, bits + n); }

std::vector<std::uint8_t> bytes(const std::vector<bool>& bits) { return std::vector<std::uint8_t>(bits.begin(), bits.end()); }

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_FibonacciTrace t{};
  ~TraceOwner() { datamunge_algorithms_FibonacciTrace_free(&t); }
  FibonacciTrace convert() const {
    FibonacciTrace out;
    out.encoding = t.encoding;
    out.values.assign(t.values, t.values + t.value_count);
    out.bits = bools(t.bits, t.bit_count);
    out.words.reserve(t.word_count);
    for (std::size_t i = 0; i < t.word_count; ++i)
      out.words.push_back({t.words[i].value, t.words[i].begin, t.words[i].delimiter_begin, t.words[i].end});
    out.work             = algorithms::convert(t.work);
    out.captured_entries = t.captured_entries;
    return out;
  }
};
/// @brief Owns a C encoding for the duration of the conversion.
struct EncodedOwner {
  datamunge_algorithms_FibonacciEncoded e{};
  ~EncodedOwner() { datamunge_algorithms_FibonacciEncoded_free(&e); }
};
/// @brief Owns a C decoding for the duration of the conversion.
struct DecodedOwner {
  datamunge_algorithms_FibonacciDecoded d{};
  ~DecodedOwner() { datamunge_algorithms_FibonacciDecoded_free(&d); }
};
} // namespace

std::uint64_t fibonacci_coding_weight(std::size_t index) {
  std::uint64_t out = 0;
  b::check(datamunge_algorithms_fibonacci_coding_weight(index, &out));
  return out;
}

std::size_t fibonacci_code_length(std::uint64_t n) {
  std::size_t out = 0;
  b::check(datamunge_algorithms_fibonacci_code_length(n, &out));
  return out;
}

void fibonacci_encode_value(std::uint64_t n, std::vector<bool>& out) {
  std::uint8_t word[DATAMUNGE_ALGORITHMS_FIBONACCI_MAX_CODE_LENGTH];
  std::size_t length = 0;
  b::check(datamunge_algorithms_fibonacci_encode_value(n, word, &length));
  if (length > std::numeric_limits<std::size_t>::max() - out.size())
    throw std::length_error("Fibonacci count overflow");
  if (out.size() + length > out.max_size())
    throw std::length_error("Fibonacci append exceeds vector maximum size");
  out.reserve(out.size() + length);
  out.insert(out.end(), word, word + length);
}

std::vector<bool> fibonacci_encode(const std::vector<std::uint64_t>& values) {
  return fibonacci_encode_work(values).bits;
}

std::vector<std::uint64_t> fibonacci_decode(const std::vector<bool>& bits) {
  return fibonacci_decode_work(bits).values;
}

FibonacciEncoded fibonacci_encode_work(const std::vector<std::uint64_t>& values) {
  EncodedOwner o;
  b::check(datamunge_algorithms_fibonacci_encode_work(values.data(), values.size(), &o.e));
  FibonacciEncoded out;
  out.bits = bools(o.e.bits, o.e.bit_count);
  out.work = convert(o.e.work);
  return out;
}

FibonacciDecoded fibonacci_decode_work(const std::vector<bool>& bits) {
  const auto in = bytes(bits);
  DecodedOwner o;
  b::check(datamunge_algorithms_fibonacci_decode_work(in.data(), in.size(), &o.d));
  FibonacciDecoded out;
  out.values.assign(o.d.values, o.d.values + o.d.value_count);
  out.work = convert(o.d.work);
  return out;
}

FibonacciTrace fibonacci_encode_trace(const std::vector<std::uint64_t>& values, std::size_t max_entries) {
  TraceOwner o;
  b::check(datamunge_algorithms_fibonacci_encode_trace(values.data(), values.size(), max_entries, &o.t));
  return o.convert();
}

FibonacciTrace fibonacci_decode_trace(const std::vector<bool>& bits, std::size_t max_entries) {
  const auto in = bytes(bits);
  TraceOwner o;
  b::check(datamunge_algorithms_fibonacci_decode_trace(in.data(), in.size(), max_entries, &o.t));
  return o.convert();
}
} // namespace datamunge::algorithms
