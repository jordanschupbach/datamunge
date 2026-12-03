/// @file modular_exponentiation.cpp
/// @brief C++ wrappers over the C powering API (datamunge/algorithms/modular_exponentiation.h).
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/modular_exponentiation.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
std::uint64_t mul_mod(std::uint64_t a, std::uint64_t b, std::uint64_t m) {
  std::uint64_t r = 0;
  base::check(datamunge_algorithms_mul_mod(a, b, m, &r));
  return r;
}
std::uint64_t mod_pow(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus) {
  std::uint64_t r = 0;
  base::check(datamunge_algorithms_mod_pow(base, exponent, modulus, &r));
  return r;
}
ModPowTrace mod_pow_trace(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus, std::size_t max_steps) {
  datamunge_algorithms_ModPowTrace c;
  base::check(datamunge_algorithms_mod_pow_trace(base, exponent, modulus, max_steps, &c));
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
    t.steps.push_back({s.bit_index, s.remaining_before, s.running_before, s.accumulator_before, s.multiply,
                       s.accumulator_after, s.squared_base});
  }
  return t;
}
} // namespace datamunge::algorithms
