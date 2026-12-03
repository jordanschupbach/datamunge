#pragma once
/// @file unary_coding.hpp
/// @brief Checked native unary coding and actual producing diagnostics.
#include <cstddef>
#include <cstdint>
#include <datamunge/algorithms/unary_coding.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <vector>
namespace datamunge::algorithms {
/// @brief Append a complete unary word after checking its output budget.
/// Writes n ones then zero. O(n) time, no shared state.
/// @param n Number of leading ones.
/// @param out Caller bits; unchanged if word would exceed1000000 total bits.
/// @throws std::length_error Complete output would exceed1000000 bits.
/// @par Example
/// @code
/// std::vector<bool>b;dm::algorithms::unary_encode_value(3,b); //1110
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline void unary_encode_value(std::uint64_t n, std::vector<bool>& out) {
  std::size_t width = 0;
  base::check(datamunge_algorithms_unary_encode_value(n, out.size(), nullptr, &width));
  out.insert(out.end(), static_cast<std::size_t>(n), true);
  out.push_back(false);
}
/// @brief Encode unary words into one owned complete stream.
/// @param values Nonnegative integers; empty accepted.
/// @return Concatenated unary words.
/// @throws std::length_error Complete stream exceeds1000000 bits.
/// @par Example
/// @code
/// auto b=dm::algorithms::unary_encode({0,1,3});
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline std::vector<bool> unary_encode(const std::vector<std::uint64_t>& values) {
  unsigned char* bits  = nullptr;
  std::size_t    count = 0;
  base::check(datamunge_algorithms_unary_encode(values.data(), values.size(), &bits, &count));
  base::CBuffer<unsigned char> owned(bits);
  std::vector<bool>            out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = bits[i] != 0;
  return out;
}
/// @brief Decode exactly count complete unary words.
/// O(bits+count) time; truncated words and trailing bits are errors, never partial success. Borrowed input unchanged; calls independent.
/// @param bits Complete stream with no trailing unread bits, at most1000000 bits.
/// @param count Nonnegative exact output count, at most1000000.
/// @return Exactly count decoded integers; empty only for count0.
/// @throws std::invalid_argument Negative count, missing terminator, too few words or trailing bits.
/// @throws std::length_error Input/output cap exceeded.
/// @par Example
/// @code
/// auto v=dm::algorithms::unary_decode({true,true,false},1); //{2}
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline std::vector<std::uint64_t> unary_decode(const std::vector<bool>& bits, int count) {
  if (count < 0 || count > 1000000 || bits.size() > 1000000)
    base::check(datamunge_algorithms_unary_decode(nullptr, bits.size(), count, nullptr));
  std::vector<unsigned char> raw(bits.begin(), bits.end());
  std::vector<std::uint64_t> out(static_cast<std::size_t>(count));
  base::check(datamunge_algorithms_unary_decode(raw.data(), raw.size(), count, out.data()));
  return out;
}

} // namespace datamunge::algorithms
