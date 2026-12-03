/// @file addition_chain.cpp
/// @brief C++ wrappers over the C addition-chain API (datamunge/algorithms/addition_chain.h).

#include <datamunge/algorithms/addition_chain.hpp>

#include <datamunge/algorithms/addition_chain.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {
/// @brief Copies a C-allocated chain into a vector and releases it.
std::vector<std::uint64_t> take_chain(datamunge_status status, std::uint64_t* data, std::size_t n) {
  base::CBuffer<std::uint64_t> owned(data);
  base::check(status);
  return std::vector<std::uint64_t>(data, data + n);
}
} // namespace

std::vector<std::uint64_t> binary_chain(std::uint64_t e) {
  std::uint64_t* data = nullptr;
  std::size_t n = 0;
  const auto st = datamunge_algorithms_binary_chain(e, &data, &n);
  return take_chain(st, data, n);
}

std::vector<std::uint64_t> window_chain(std::uint64_t e, int k) {
  std::uint64_t* data = nullptr;
  std::size_t n = 0;
  const auto st = datamunge_algorithms_window_chain(e, k, &data, &n);
  return take_chain(st, data, n);
}

bool is_addition_chain(const std::vector<std::uint64_t>& chain) {
  return datamunge_algorithms_is_addition_chain(chain.data(), chain.size()) != 0;
}

std::vector<std::pair<std::size_t, std::size_t>> chain_steps(const std::vector<std::uint64_t>& chain) {
  datamunge_algorithms_ChainStep* data = nullptr;
  std::size_t n = 0;
  const auto st = datamunge_algorithms_chain_steps(chain.data(), chain.size(), &data, &n);
  base::CBuffer<datamunge_algorithms_ChainStep> owned(data);
  base::check(st);
  std::vector<std::pair<std::size_t, std::size_t>> steps;
  steps.reserve(n);
  for (std::size_t s = 0; s < n; ++s) steps.emplace_back(data[s].i, data[s].j);
  return steps;
}

std::uint64_t mod_pow_chain(std::uint64_t base, const std::vector<std::uint64_t>& chain, std::uint64_t modulus) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_mod_pow_chain(base, chain.data(), chain.size(), modulus, &out));
  return out;
}

int chain_lower_bound(std::uint64_t e) {
  int out = 0;
  base::check(datamunge_algorithms_chain_lower_bound(e, &out));
  return out;
}

} // namespace datamunge::algorithms
