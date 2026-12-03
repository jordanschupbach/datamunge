#pragma once
/// @file truncated_binary.hpp
/// @brief Checked truncated binary operations and producer diagnostics.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <datamunge/algorithms/truncated_binary.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <vector>
namespace datamunge::algorithms {
/// @brief Append one checked truncated-binary codeword.
/// k=floor(log2 n); u=2^(k+1)-n computed wide. n1 uses zero bits. No shared state. O(log n) time.
/// @param v Symbol below n.
/// @param n Positive alphabet size, entire uint64 range supported.
/// @param out Caller-owned bits; unchanged on invalid input.
/// @throws std::invalid_argument n0 or v>=n.
/// @par Example
/// @code
/// std::vector<bool> bits; dm::algorithms::truncated_binary_encode_value(4,5,bits); //111
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline void
truncated_binary_encode_value(std::uint64_t v, std::uint64_t n, std::vector<bool>& out) {
  unsigned char bits[DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_MAX_BITS];
  std::size_t   width = 0;
  base::check(datamunge_algorithms_truncated_binary_encode_value(v, n, bits, &width));
  for (std::size_t i = 0; i < width; ++i)
    out.push_back(bits[i] != 0);
}
/// @brief Encode an owned bit stream for known alphabet size.
/// @param values Symbols, all below n.
/// @param n Positive alphabet size.
/// @return Concatenated bits, empty accepted.
/// @throws std::invalid_argument Invalid alphabet or symbol.
/// @par Example
/// @code
/// auto bits=dm::algorithms::truncated_binary_encode({0,4},5);
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline std::vector<bool> truncated_binary_encode(
    const std::vector<std::uint64_t>& values,
    std::uint64_t                     n) {
  unsigned char* bits  = nullptr;
  std::size_t    count = 0;
  base::check(
      datamunge_algorithms_truncated_binary_encode(values.data(), values.size(), n, &bits, &count));
  base::CBuffer<unsigned char> owned(bits);
  std::vector<bool>            out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = bits[i] != 0;
  return out;
}
/// @brief Decode exactly count symbols from a complete bit stream.
/// O(count*log n) time and O(count) output. No partial result on error; input unchanged, calls independent.
/// @param bits Complete stream; trailing bits are rejected.
/// @param n Positive alphabet size; n1 decodes count zeros from empty bits.
/// @param count Nonnegative output count, at most1000000.
/// @return Exactly count decoded symbols.
/// @throws std::invalid_argument Zero alphabet, negative count, truncated stream or trailing bits.
/// @throws std::length_error Output count exceeds1000000.
/// @par Example
/// @code
/// auto v=dm::algorithms::truncated_binary_decode({false,false},5,1); //{0}
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline std::vector<std::uint64_t>
truncated_binary_decode(const std::vector<bool>& bits, std::uint64_t n, int count) {
  std::vector<unsigned char> raw(bits.begin(), bits.end());
  std::vector<std::uint64_t> out(count > 0 && count <= 1000000 ? std::size_t(count) : 0);
  base::check(datamunge_algorithms_truncated_binary_decode(raw.data(), raw.size(), n, count, out.data()));
  return out;
}

} // namespace datamunge::algorithms
