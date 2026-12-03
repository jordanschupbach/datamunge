/// @file chacha20_analysis.cpp
/// @brief Native simulation-key expansion and preflighted actual ChaCha20 draw inspection.
#include <datamunge/random/chacha20_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
namespace datamunge::random {

std::array<std::uint32_t, 8> chacha20_seed_key(std::uint64_t seed) {
  std::array<std::uint32_t, 8> key{};
  datamunge_random_chacha20_seed_key(seed, key.data());
  return key;
}

std::vector<ChaCha20Draw> chacha20_trace(ChaCha20& engine, std::size_t count) {
  base::check(datamunge_random_chacha20_trace(engine.native(), count, nullptr));
  std::vector<datamunge_random_ChaCha20Draw> draws(count);
  base::check(datamunge_random_chacha20_trace(engine.native(), count, draws.data()));
  std::vector<ChaCha20Draw> result;
  result.reserve(count);
  for (const auto& d : draws) result.push_back({d.counter, d.word_index, d.remaining_before, d.value});
  return result;
}
} // namespace datamunge::random
