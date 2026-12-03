/// @file newton_division.cpp
/// @brief C++ wrappers over the C Newton division API (newton_division.h).
#include <datamunge/algorithms/newton_division.h>
#include <datamunge/algorithms/newton_division.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
NewtonDivisionRun convert(const datamunge_algorithms_NewtonDivisionRun& c) {
  NewtonDivisionRun r;
  r.quotient             = c.quotient;
  r.numerator_mantissa   = c.numerator_mantissa;
  r.denominator_mantissa = c.denominator_mantissa;
  r.numerator_exponent   = c.numerator_exponent;
  r.denominator_exponent = c.denominator_exponent;
  r.seed                 = c.seed;
  r.reciprocal           = c.reciprocal;
  r.updates              = c.updates;
  r.stationary           = c.stationary;
  r.zero_shortcut        = c.zero_shortcut;
  r.underflowed          = c.underflowed;
  r.subnormal            = c.subnormal;
  return r;
}
} // namespace
double newton_raphson_division(double n, double d) {
  double out = 0;
  base::check(datamunge_algorithms_newton_raphson_division(n, d, &out));
  return out;
}
NewtonDivisionRun newton_division_run(double n, double d) {
  datamunge_algorithms_NewtonDivisionRun c;
  base::check(datamunge_algorithms_newton_division_run(n, d, &c));
  return convert(c);
}
NewtonDivisionTrace newton_division_trace(double n, double d, std::size_t cap) {
  datamunge_algorithms_NewtonDivisionTrace c;
  base::check(datamunge_algorithms_newton_division_trace(n, d, cap, &c));
  NewtonDivisionTrace t;
  t.numerator   = c.numerator;
  t.denominator = c.denominator;
  t.run         = convert(c.run);
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.before, s.product, s.factor, s.after, s.residual_before, s.residual_after});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<std::pair<double, double>> newton_division_demo_pairs() {
  datamunge_algorithms_NewtonDivisionPair p[DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT];
  datamunge_algorithms_newton_division_demo_pairs(p);
  std::vector<std::pair<double, double>> out;
  out.reserve(DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT);
  for (const auto& x : p)
    out.emplace_back(x.numerator, x.denominator);
  return out;
}
NewtonDivisionCheck newton_division_check(std::size_t samples, std::uint64_t seed) {
  datamunge_algorithms_NewtonDivisionCheck c;
  base::check(datamunge_algorithms_newton_division_check(samples, seed, &c));
  return {c.checked, c.max_relative_error, c.worst_index};
}
} // namespace datamunge::algorithms
