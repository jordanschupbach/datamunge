/// @file miller_rabin.cpp
/// @brief C++ wrappers over the C Miller-Rabin API (miller_rabin.h).
#include <datamunge/algorithms/miller_rabin.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy a C modular-power trace into the owned C++ record.
ModPowTrace convert(const datamunge_algorithms_ModPowTrace& c) {
  ModPowTrace t;
  t.base         = c.base;
  t.exponent     = c.exponent;
  t.modulus      = c.modulus;
  t.initial_base = c.initial_base;
  t.result       = c.result;
  t.work         = {c.work.bits, c.work.squarings, c.work.accumulator_products, c.work.products};
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back(
        {s.bit_index, s.remaining_before, s.running_before, s.accumulator_before, s.multiply, s.accumulator_after,
         s.squared_base});
  }
  return t;
}
} // namespace
bool is_strong_probable_prime_base(std::uint64_t n, std::uint64_t a) {
  return datamunge_algorithms_is_strong_probable_prime_base(n, a);
}
MillerRabinRoundTrace miller_rabin_round_trace(std::uint64_t n, std::uint64_t a, std::size_t cap) {
  datamunge_algorithms_MillerRabinRoundTrace c;
  base::check(datamunge_algorithms_miller_rabin_round_trace(n, a, cap, &c));
  MillerRabinRoundTrace t;
  t.n            = c.n;
  t.base         = c.base;
  t.reduced_base = c.reduced_base;
  t.d            = c.d;
  t.s            = c.s;
  t.passed       = c.passed;
  if (c.powered)
    t.powering = convert(c.powering);
  t.residues.assign(c.residues, c.residues + c.residue_count);
  return t;
}
bool is_probable_prime(std::uint64_t n) {
  return datamunge_algorithms_is_probable_prime(n);
}
} // namespace datamunge::algorithms
