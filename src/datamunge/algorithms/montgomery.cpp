/// @file montgomery.cpp
/// @brief C++ wrapper over the C Montgomery context (datamunge/algorithms/montgomery.h).
#include <datamunge/algorithms/montgomery.h>
#include <datamunge/algorithms/montgomery.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief The C context of a validated modulus.
datamunge_algorithms_MontgomeryContext context(std::uint64_t n) {
  datamunge_algorithms_MontgomeryContext c;
  base::check(datamunge_algorithms_MontgomeryContext_init(&c, n));
  return c;
}
/// @brief C reduction record to the C++ struct.
MontgomeryReduction convert(const datamunge_algorithms_MontgomeryReduction& r) {
  return {r.left, r.right, r.product_low, r.product_high, r.correction, r.sum_carry, r.quotient_low, r.subtracted, r.result};
}
} // namespace
MontgomeryContext::MontgomeryContext(std::uint64_t n) : n_(n) {
  const auto c = context(n);
  nprime_      = c.nprime;
  r_           = c.r;
  r2_          = c.r2;
  for (std::size_t i = 0; i < 6; ++i)
    inverse_[i] = c.inverse[i];
}
std::uint64_t MontgomeryContext::redc(std::uint64_t a, std::uint64_t b, MontgomeryReduction* out) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  datamunge_algorithms_MontgomeryReduction     r;
  const auto v = datamunge_algorithms_MontgomeryContext_redc(&c, a, b, out ? &r : nullptr);
  if (out)
    *out = convert(r);
  return v;
}
std::uint64_t MontgomeryContext::reduce(std::uint64_t a, std::uint64_t b) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  std::uint64_t                                v = 0;
  base::check(datamunge_algorithms_MontgomeryContext_reduce(&c, a, b, &v));
  return v;
}
MontgomeryReduction MontgomeryContext::reduce_trace(std::uint64_t a, std::uint64_t b) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  datamunge_algorithms_MontgomeryReduction     r;
  base::check(datamunge_algorithms_MontgomeryContext_reduce_trace(&c, a, b, &r));
  return convert(r);
}
std::uint64_t MontgomeryContext::multiply(std::uint64_t a, std::uint64_t b) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  return datamunge_algorithms_MontgomeryContext_multiply(&c, a, b);
}
std::uint64_t MontgomeryContext::run_power(
    std::uint64_t         base,
    std::uint64_t         exponent,
    MontgomeryPowerTrace* out) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  if (!out)
    return datamunge_algorithms_MontgomeryContext_run_power(&c, base, exponent, nullptr);
  datamunge_algorithms_MontgomeryPowerTrace t{};
  const auto v = datamunge_algorithms_MontgomeryContext_run_power(&c, base, exponent, &t);
  out->initial_running     = t.initial_running;
  out->initial_accumulator = t.initial_accumulator;
  out->reductions          = t.reductions;
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out->steps.push_back({s.remaining, s.running, s.accumulator_before, s.multiplied, s.accumulator_after, s.squared});
  }
  return v;
}
std::uint64_t MontgomeryContext::power(std::uint64_t base, std::uint64_t exponent) const {
  return run_power(base, exponent, nullptr);
}
MontgomeryPowerTrace
MontgomeryContext::power_trace(std::uint64_t base, std::uint64_t exponent, std::size_t cap) const {
  const datamunge_algorithms_MontgomeryContext c{n_, nprime_, r_, r2_, {}};
  datamunge_algorithms_MontgomeryPowerTrace    t;
  base::check(datamunge_algorithms_MontgomeryContext_power_trace(&c, base, exponent, cap, &t));
  MontgomeryPowerTrace out;
  out.base                = t.base;
  out.exponent            = t.exponent;
  out.modulus             = t.modulus;
  out.initial_running     = t.initial_running;
  out.initial_accumulator = t.initial_accumulator;
  out.result              = t.result;
  out.reductions          = t.reductions;
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back({s.remaining, s.running, s.accumulator_before, s.multiplied, s.accumulator_after, s.squared});
  }
  return out;
}
std::uint64_t montgomery_multiply(std::uint64_t a, std::uint64_t b, std::uint64_t n) {
  std::uint64_t v = 0;
  base::check(datamunge_algorithms_montgomery_multiply(a, b, n, &v));
  return v;
}
} // namespace datamunge::algorithms
