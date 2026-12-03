/// @file range_coding.cpp
/// @brief C++ API over the C range coder (datamunge/algorithms/range_coding.h).
#include <datamunge/algorithms/range_coding.h>
#include <datamunge/algorithms/range_coding.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
/// @brief Canonical static range coding implementation.
namespace datamunge::algorithms {
namespace {
/// @brief C view of the options.
/// @param o Options.
/// @return The C options.
datamunge_algorithms_RangeCodingOptions c_options(const RangeCodingOptions& o) {
  return {o.max_symbols, o.max_bytes, o.max_alphabet, o.max_trace_entries};
}
/// @brief Converts a C result; input symbols/bytes are supplied by the caller side.
/// @param r C result (released by the caller).
/// @return The C++ result without symbols/bytes for the input side.
RangeCodingResult convert(const datamunge_algorithms_RangeCodingResult& r) {
  RangeCodingResult out;
  out.symbols.assign(r.symbols, r.symbols + r.symbol_count);
  out.bytes.assign(r.bytes, r.bytes + r.byte_count);
  out.cumulative.assign(r.cumulative, r.cumulative + r.cumulative_count);
  out.steps.reserve(r.step_count);
  for (std::size_t i = 0; i < r.step_count; ++i) {
    const auto&     s = r.steps[i];
    RangeSymbolStep step;
    step.symbol          = s.symbol;
    step.low_before      = s.low_before;
    step.range_before    = s.range_before;
    step.unit            = s.unit;
    step.low_narrowed    = s.low_narrowed;
    step.range_narrowed  = s.range_narrowed;
    step.low_after       = s.low_after;
    step.range_after     = s.range_after;
    step.code_before     = s.code_before;
    step.code_after      = s.code_after;
    step.position_before = s.position_before;
    step.position_after  = s.position_after;
    step.shifts.reserve(s.shift_count);
    for (std::size_t k = 0; k < s.shift_count; ++k) {
      const auto& b = r.shifts[s.shift_offset + k];
      step.shifts.push_back({b.low_before, b.range_before, b.adjusted_range, b.corrected, b.byte, b.low_after,
                             b.range_after, b.code_before, b.code_after});
    }
    out.steps.push_back(std::move(step));
  }
  out.decoding         = r.decoding;
  out.renormalizations = r.renormalizations;
  out.stream_position  = r.stream_position;
  out.final_low        = r.final_low;
  out.final_range      = r.final_range;
  out.final_code       = r.final_code;
  return out;
}
/// @brief Owns a C result.
struct Owner {
  datamunge_algorithms_RangeCodingResult* p; ///< Owned result.
  ~Owner() { datamunge_algorithms_RangeCodingResult_free(p); }
};
/// @brief Runs the C encoder.
/// @param symbols Symbols.
/// @param frequency Model.
/// @param o Policies.
/// @param capture Record steps.
/// @return The result.
RangeCodingResult encode(
    const std::vector<int>&           symbols,
    const std::vector<std::uint32_t>& frequency,
    const RangeCodingOptions&         o,
    bool                              capture) {
  const auto                             c = c_options(o);
  datamunge_algorithms_RangeCodingResult r{};
  base::check(datamunge_algorithms_range_encode(symbols.data(), symbols.size(), frequency.data(), frequency.size(),
                                                &c, capture, &r));
  Owner owner{&r};
  auto  out    = convert(r);
  out.symbols  = symbols;
  return out;
}
/// @brief Runs the C decoder.
/// @param bytes Stream.
/// @param frequency Model.
/// @param count Symbols to decode.
/// @param o Policies.
/// @param capture Record steps.
/// @return The result.
RangeCodingResult decode(
    const std::vector<std::uint8_t>&  bytes,
    const std::vector<std::uint32_t>& frequency,
    std::size_t                       count,
    const RangeCodingOptions&         o,
    bool                              capture) {
  const auto                             c = c_options(o);
  datamunge_algorithms_RangeCodingResult r{};
  base::check(datamunge_algorithms_range_decode(bytes.data(), bytes.size(), frequency.data(), frequency.size(), count,
                                                &c, capture, &r));
  Owner owner{&r};
  auto  out = convert(r);
  out.bytes = bytes;
  return out;
}
} // namespace
RangeCodingResult range_encode_run(
    const std::vector<int>&           symbols,
    const std::vector<std::uint32_t>& frequency,
    const RangeCodingOptions&         o) {
  return encode(symbols, frequency, o, false);
}
RangeCodingResult range_encode_trace(
    const std::vector<int>&           symbols,
    const std::vector<std::uint32_t>& frequency,
    const RangeCodingOptions&         o) {
  return encode(symbols, frequency, o, true);
}
RangeCodingResult range_decode_run(
    const std::vector<std::uint8_t>&  bytes,
    const std::vector<std::uint32_t>& frequency,
    std::size_t                       count,
    const RangeCodingOptions&         o) {
  return decode(bytes, frequency, count, o, false);
}
RangeCodingResult range_decode_trace(
    const std::vector<std::uint8_t>&  bytes,
    const std::vector<std::uint32_t>& frequency,
    std::size_t                       count,
    const RangeCodingOptions&         o) {
  return decode(bytes, frequency, count, o, true);
}
std::vector<std::uint8_t> range_encode(
    const std::vector<int>&           symbols,
    const std::vector<std::uint32_t>& frequency) {
  return range_encode_run(symbols, frequency).bytes;
}
std::vector<int> range_decode(
    const std::vector<std::uint8_t>&  bytes,
    const std::vector<std::uint32_t>& frequency,
    int                               count) {
  if (count < 0)
    throw std::invalid_argument("range coding: negative symbol count");
  return range_decode_run(bytes, frequency, static_cast<std::size_t>(count)).symbols;
}
std::vector<int> range_frequency_pattern(
    const std::vector<std::uint32_t>& frequency,
    std::size_t                       repetitions,
    std::size_t                       max_symbols) {
  int*        p = nullptr;
  std::size_t n = 0;
  base::check(datamunge_algorithms_range_frequency_pattern(frequency.data(), frequency.size(), repetitions,
                                                           max_symbols, &p, &n));
  struct Free {
    int* p;
    ~Free() { datamunge_free(p); }
  } owner{p};
  return std::vector<int>(p, p + n);
}
} // namespace datamunge::algorithms
