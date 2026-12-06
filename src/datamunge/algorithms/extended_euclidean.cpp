/// @file extended_euclidean.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/extended_euclidean.h).
#include "int128_bridge.hpp"

#include <datamunge/algorithms/extended_euclidean.h>
#include <datamunge/algorithms/extended_euclidean.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

ExtendedGcdCertificate convert(const datamunge_algorithms_ExtendedGcdCertificate& c) {
  ExtendedGcdCertificate out;
  out.gcd = c.gcd;
  out.x   = c.x;
  out.y   = c.y;
  return out;
}

EuclidOutcome convert(const datamunge_algorithms_EuclidOutcome& o) {
  EuclidOutcome out;
  out.certificate               = convert(o.certificate);
  out.work.divisions            = o.work.divisions;
  out.work.coefficient_updates  = o.work.coefficient_updates;
  out.work.sign_normalized      = o.work.sign_normalized;
  return out;
}

EuclidTrace convert(const datamunge_algorithms_EuclidTrace& t) {
  EuclidTrace out;
  out.a       = t.a;
  out.b       = t.b;
  out.outcome = convert(t.outcome);
  out.rows.reserve(t.row_count);
  for (std::size_t i = 0; i < t.row_count; ++i) {
    const auto& r = t.rows[i];
    out.rows.push_back({wide_bridge::to_signed(r.remainder), wide_bridge::to_signed(r.s), wide_bridge::to_signed(r.t), wide_bridge::to_signed(r.quotient), r.divided});
  }
  out.captured_entries = t.captured_entries;
  return out;
}

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_EuclidTrace t{};
  ~TraceOwner() { datamunge_algorithms_EuclidTrace_free(&t); }
};
/// @brief Owns a C modular-inverse trace for the duration of the conversion.
struct InverseOwner {
  datamunge_algorithms_ModularInverseTrace t{};
  ~InverseOwner() { datamunge_algorithms_ModularInverseTrace_free(&t); }
};
} // namespace

ExtendedGcd extended_gcd(std::int64_t a, std::int64_t b) {
  datamunge_algorithms_ExtendedGcd out{};
  b::check(datamunge_algorithms_extended_gcd(a, b, &out));
  return {out.gcd, out.x, out.y};
}

ExtendedGcdCertificate extended_gcd_certificate(std::int64_t a, std::int64_t b) {
  datamunge_algorithms_ExtendedGcdCertificate out{};
  b::check(datamunge_algorithms_extended_gcd_certificate(a, b, &out));
  return convert(out);
}

EuclidOutcome extended_gcd_work(std::int64_t a, std::int64_t b) {
  datamunge_algorithms_EuclidOutcome out{};
  b::check(datamunge_algorithms_extended_gcd_work(a, b, &out));
  return convert(out);
}

EuclidTrace extended_gcd_trace(std::int64_t a, std::int64_t b, std::size_t max_rows) {
  TraceOwner o;
  b::check(datamunge_algorithms_extended_gcd_trace(a, b, max_rows, &o.t));
  return convert(o.t);
}

bool bezout_certificate_valid(std::int64_t a, std::int64_t b, const ExtendedGcdCertificate& c) noexcept {
  const datamunge_algorithms_ExtendedGcdCertificate cc{c.gcd, c.x, c.y};
  return datamunge_algorithms_bezout_certificate_valid(a, b, &cc);
}

std::int64_t modular_inverse(std::int64_t a, std::int64_t m) {
  std::int64_t out = 0;
  b::check(datamunge_algorithms_modular_inverse(a, m, &out));
  return out;
}

ModularInverseTrace modular_inverse_trace(std::int64_t a, std::int64_t m, std::size_t max_rows) {
  InverseOwner o;
  b::check(datamunge_algorithms_modular_inverse_trace(a, m, max_rows, &o.t));
  ModularInverseTrace out;
  out.value   = o.t.value;
  out.modulus = o.t.modulus;
  out.inverse = o.t.inverse;
  out.euclid  = convert(o.t.euclid);
  return out;
}
} // namespace datamunge::algorithms
