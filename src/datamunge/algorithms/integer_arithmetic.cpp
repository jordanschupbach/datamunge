/// @file integer_arithmetic.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/integer_arithmetic.h).
#include "int128_bridge.hpp"

#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/algorithms/integer_arithmetic.hpp>
namespace datamunge::algorithms {
std::uint64_t integer_sqrt_u64(std::uint64_t n) noexcept { return datamunge_algorithms_integer_sqrt_u64(n); }
std::uint64_t integer_sqrt_u128(unsigned __int128 n) noexcept { return datamunge_algorithms_integer_sqrt_u128(wide_bridge::from_unsigned(n)); }
std::string uint128_text(unsigned __int128 value) {
  char buffer[DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE];
  const std::size_t n = datamunge_algorithms_uint128_text(wide_bridge::from_unsigned(value), buffer);
  return std::string(buffer, n);
}
std::string int128_text(__int128 value) {
  char buffer[DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE];
  const std::size_t n = datamunge_algorithms_int128_text(wide_bridge::from_signed(value), buffer);
  return std::string(buffer, n);
}
} // namespace datamunge::algorithms
