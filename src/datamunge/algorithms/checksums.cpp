/// @file checksums.cpp
/// @brief C++ API over the C Adler-32 kernels (datamunge/algorithms/checksums.h).

#include <datamunge/algorithms/checksums.h>
#include <datamunge/algorithms/checksums.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief The bytes of @p s.
/// @param s The text.
/// @return Pointer to its bytes.
const unsigned char* bytes(std::string_view s) noexcept { return reinterpret_cast<const unsigned char*>(s.data()); }
} // namespace

std::uint32_t adler32_update(std::uint32_t adler, std::string_view data) {
  return datamunge_algorithms_adler32_update(adler, bytes(data), data.size());
}

std::uint32_t adler32_combine(std::uint32_t adler1, std::uint32_t adler2, std::uint64_t length2) {
  return datamunge_algorithms_adler32_combine(adler1, adler2, length2);
}

std::uint32_t adler32_roll(std::uint32_t adler, std::size_t window, unsigned char out, unsigned char in) {
  return datamunge_algorithms_adler32_roll(adler, window, out, in);
}

std::vector<std::uint32_t> adler32_windows(std::string_view data, std::size_t window) {
  std::vector<std::uint32_t> sums;
  if (window != 0 && data.size() >= window) sums.resize(data.size() - window + 1);
  std::size_t count = 0;
  base::check(datamunge_algorithms_adler32_windows(bytes(data), data.size(), window, sums.data(), &count));
  sums.resize(count);
  return sums;
}

double adler32_collision_probability(std::uint64_t length, double byte_variance) {
  double out = 0.0;
  base::check(datamunge_algorithms_adler32_collision_probability(length, byte_variance, &out));
  return out;
}

} // namespace datamunge::algorithms
