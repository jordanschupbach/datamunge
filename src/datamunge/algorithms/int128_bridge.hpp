/// @file int128_bridge.hpp
/// @brief Preserve the C++ wide integer API when linked to a software C core.
#pragma once

#include <datamunge/algorithms/integer_arithmetic.h>

/// @brief Translate between the C and C++ wide-integer representations.
namespace datamunge::algorithms::wide_bridge {

/// @brief Convert the native C++ unsigned value to the linked C representation.
inline datamunge_algorithms_uint128 from_unsigned(unsigned __int128 value) noexcept {
  return datamunge_algorithms_uint128_from_words(static_cast<uint64_t>(value >> 64), static_cast<uint64_t>(value));
}

/// @brief Convert the native C++ signed value to the linked C representation.
inline datamunge_algorithms_int128 from_signed(__int128 value) noexcept {
  return datamunge_algorithms_int128_from_bits(from_unsigned(static_cast<unsigned __int128>(value)));
}

/// @brief Recover the exact unsigned value carried by the C representation.
inline unsigned __int128 to_unsigned(datamunge_algorithms_uint128 value) noexcept {
  return (static_cast<unsigned __int128>(datamunge_algorithms_uint128_high(value)) << 64) |
         datamunge_algorithms_uint128_low(value);
}

/// @brief Recover the signed value carried by the C representation.
inline __int128 to_signed(datamunge_algorithms_int128 value) noexcept {
  return static_cast<__int128>(to_unsigned(datamunge_algorithms_int128_bits(value)));
}

} // namespace datamunge::algorithms::wide_bridge
