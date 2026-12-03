/// @file mt19937_64_analysis.cpp
/// @brief MT19937-64 twist/tempering inspection, inverse output map and conformance tables.
#include <datamunge/random/mt19937_64_analysis.hpp>
#include <datamunge/random/random.hpp>
#include <format>
#include <random>
#include <stdexcept>
namespace datamunge::random {
std::array<std::uint64_t, 4>
mt19937_64_twist_steps(std::uint64_t left, std::uint64_t right, std::uint64_t lag) noexcept {
  std::array<std::uint64_t, 4> out{};
  datamunge_random_mt19937_64_twist(left, right, lag, out.data());
  return out;
}
std::array<std::uint64_t, 5> mt19937_64_temper_steps(std::uint64_t word) noexcept {
  std::array<std::uint64_t, 5> out{};
  datamunge_random_mt19937_64_temper(word, out.data());
  return out;
}
std::uint64_t mt19937_64_untemper(std::uint64_t output) noexcept { return datamunge_random_mt19937_64_untemper(output); }
MersenneTwister64 MersenneTwister64::from_output_block(
    const std::array<std::uint64_t, 312>& outputs) {
  MersenneTwister64 clone(0);
  for (std::size_t i = 0; i < outputs.size(); ++i)
    clone.state_[i] = mt19937_64_untemper(outputs[i]);
  clone.index_ = 312;
  return clone;
}
dstruct::DataFrame mt19937_64_conformance(
    const std::vector<std::uint64_t>& seeds,
    std::size_t                       draws) {
  if (!draws)
    throw std::invalid_argument("MT19937-64 conformance: draws must be positive");
  std::vector<std::string> seed, nfirst, sfirst, nlast, slast;
  std::vector<double>      counts, mismatches;
  for (auto value : seeds) {
    MersenneTwister64 native(value);
    std::mt19937_64   standard(value);
    std::uint64_t     a = 0, b = 0, first_a = 0, first_b = 0;
    std::size_t       errors = 0;
    for (std::size_t i = 0; i < draws; ++i) {
      a = native.next_u64();
      b = standard();
      if (!i) {
        first_a = a;
        first_b = b;
      }
      errors += a != b;
    }
    seed.push_back(std::format("{:016x}", value));
    counts.push_back(draws);
    mismatches.push_back(errors);
    nfirst.push_back(std::format("{:016x}", first_a));
    sfirst.push_back(std::format("{:016x}", first_b));
    nlast.push_back(std::format("{:016x}", a));
    slast.push_back(std::format("{:016x}", b));
  }
  dstruct::DataFrame out;
  out.add_column("seed", seed);
  out.add_column("draws", counts);
  out.add_column("mismatches", mismatches);
  out.add_column("native_first", nfirst);
  out.add_column("standard_first", sfirst);
  out.add_column("native_last", nlast);
  out.add_column("standard_last", slast);
  return out;
}
} // namespace datamunge::random
