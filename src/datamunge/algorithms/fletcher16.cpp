/// @file
/// @brief C++ API over the C implementation (datamunge/algorithms/fletcher16.h).
#include <datamunge/algorithms/fletcher16.h>
#include <datamunge/algorithms/fletcher16.hpp>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical numerical and combinatorial algorithms.
namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_Fletcher16Trace t{};
  ~TraceOwner() { datamunge_algorithms_Fletcher16Trace_free(&t); }
};
/// @brief Owns a C flip scan for the duration of the conversion.
struct FlipOwner {
  datamunge_algorithms_Fletcher16FlipScan s{};
  ~FlipOwner() { datamunge_algorithms_Fletcher16FlipScan_free(&s); }
};
} // namespace

std::uint16_t fletcher16(const std::string& data) { return datamunge_algorithms_fletcher16(b::text(data)); }

std::uint16_t fletcher16_update(std::uint16_t checksum, std::string_view data) {
  std::uint16_t out = 0;
  b::check(datamunge_algorithms_fletcher16_update(checksum, b::text(data), &out));
  return out;
}

std::uint16_t fletcher16_combine(std::uint16_t left, std::uint16_t right, std::uint64_t right_length) {
  std::uint16_t out = 0;
  b::check(datamunge_algorithms_fletcher16_combine(left, right, right_length, &out));
  return out;
}

Fletcher16Trace fletcher16_trace(std::string_view data, std::size_t max_bytes) {
  TraceOwner o;
  b::check(datamunge_algorithms_fletcher16_trace(b::text(data), max_bytes, &o.t));
  Fletcher16Trace out;
  out.checksum = o.t.checksum;
  out.sum1     = o.t.sum1;
  out.sum2     = o.t.sum2;
  out.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    out.steps.push_back({s.index, s.byte, s.before_a, s.before_b, s.after_a, s.after_b});
  }
  return out;
}

Fletcher16FlipScan fletcher16_flip_scan(std::string_view data, std::size_t max_bytes_processed) {
  FlipOwner o;
  b::check(datamunge_algorithms_fletcher16_flip_scan(b::text(data), max_bytes_processed, &o.s));
  Fletcher16FlipScan out;
  out.checksum        = o.s.checksum;
  out.bytes_processed = o.s.bytes_processed;
  out.detected        = o.s.detected;
  out.flips.reserve(o.s.flip_count);
  for (std::size_t i = 0; i < o.s.flip_count; ++i) {
    const auto& f = o.s.flips[i];
    out.flips.push_back({f.bit, f.checksum, f.delta_a, f.delta_b, f.detected});
  }
  return out;
}

Fletcher16ReplacementScan fletcher16_replacement_scan(
    std::string_view data,
    std::size_t      index,
    std::size_t      max_bytes_processed) {
  datamunge_algorithms_Fletcher16ReplacementScan s;
  b::check(datamunge_algorithms_fletcher16_replacement_scan(b::text(data), index, max_bytes_processed, &s));
  Fletcher16ReplacementScan out;
  out.checksum        = s.checksum;
  out.index           = s.index;
  out.original        = s.original;
  out.bytes_processed = s.bytes_processed;
  out.changed         = s.changed;
  out.detected        = s.detected;
  out.missed          = s.missed;
  out.replacements.reserve(256);
  for (const auto& r : s.replacements) out.replacements.push_back({r.replacement, r.checksum, r.changed, r.detected});
  return out;
}

std::uint16_t fletcher16_transposition_delta(std::uint64_t distance, std::uint8_t left, std::uint8_t right) {
  return datamunge_algorithms_fletcher16_transposition_delta(distance, left, right);
}

std::uint32_t byte_sum32(std::string_view data) { return datamunge_algorithms_byte_sum32(b::text(data)); }

std::string checksum_swap_bytes(std::string_view data, std::size_t first, std::size_t second) {
  if (first >= data.size() || second >= data.size()) {
    b::check(datamunge_algorithms_checksum_swap_bytes(b::text(data), first, second, nullptr));
  }
  std::string out(data.size(), '\0');
  b::check(datamunge_algorithms_checksum_swap_bytes(b::text(data), first, second, out.data()));
  return out;
}
} // namespace datamunge::algorithms
