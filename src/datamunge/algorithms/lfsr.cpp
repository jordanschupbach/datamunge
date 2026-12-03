/// @file lfsr.cpp
/// @brief C++ API over the C LFSR kernels (datamunge/algorithms/lfsr.h).

#include <datamunge/algorithms/lfsr.h>
#include <datamunge/algorithms/lfsr.hpp>

#include <algorithm>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

std::vector<int> lfsr_sequence(const std::vector<int>& connection, const std::vector<int>& seed, std::size_t n) {
  // Validate before sizing the output so argument errors take precedence over allocation.
  base::check(datamunge_algorithms_lfsr_sequence(connection.data(), connection.size(), seed.data(), seed.size(), 0,
                                                 nullptr));
  std::vector<int> s(n);
  base::check(datamunge_algorithms_lfsr_sequence(connection.data(), connection.size(), seed.data(), seed.size(), n,
                                                 s.data()));
  return s;
}

long long lfsr_period(const std::vector<int>& connection, const std::vector<int>& seed, long long max_steps) {
  long long out = 0;
  base::check(datamunge_algorithms_lfsr_period(connection.data(), connection.size(), seed.data(), seed.size(),
                                               max_steps, &out));
  return out;
}

std::vector<int> lfsr_seed(long long code, int length) {
  std::vector<int> seed(static_cast<std::size_t>(std::max(length, 0)));
  datamunge_algorithms_lfsr_seed(code, length, seed.data());
  return seed;
}

std::vector<int> lfsr_correlation_scan(const std::vector<int>& connection, const std::vector<int>& observed) {
  const std::size_t L = connection.empty() ? 0 : connection.size() - 1;
  std::vector<int>  score(L >= 1 && L <= 30 ? std::size_t{1} << L : 0);
  base::check(datamunge_algorithms_lfsr_correlation_scan(connection.data(), connection.size(), observed.data(),
                                                         observed.size(), score.data()));
  return score;
}

std::vector<int> linear_complexity_profile(const std::vector<int>& s) {
  std::vector<int> profile(s.size());
  base::check(datamunge_algorithms_linear_complexity_profile(s.data(), s.size(), profile.data()));
  return profile;
}

/// Rueppel's mean linear complexity of n fair bits; see the declaration in lfsr.hpp.
double expected_linear_complexity(std::size_t n) {
  return datamunge_algorithms_expected_linear_complexity(n);
}

std::vector<int> geffe_sequence(const std::vector<int>& x1, const std::vector<int>& x2, const std::vector<int>& x3) {
  std::vector<int> z(std::min({x1.size(), x2.size(), x3.size()}));
  datamunge_algorithms_geffe_sequence(x1.data(), x1.size(), x2.data(), x2.size(), x3.data(), x3.size(), z.data());
  return z;
}

std::vector<int> bytes_to_bits(std::string_view text) {
  std::vector<int> bits(8 * text.size());
  datamunge_algorithms_bytes_to_bits(base::text(text), bits.data());
  return bits;
}

std::string bits_to_bytes(const std::vector<int>& bits) {
  std::string out((bits.size() + 7) / 8, '\0');
  datamunge_algorithms_bits_to_bytes(bits.data(), bits.size(), out.data());
  return out;
}

std::vector<int> xor_bits(const std::vector<int>& a, const std::vector<int>& b) {
  std::vector<int> c(std::min(a.size(), b.size()));
  datamunge_algorithms_xor_bits(a.data(), a.size(), b.data(), b.size(), c.data());
  return c;
}

}  // namespace datamunge::algorithms
