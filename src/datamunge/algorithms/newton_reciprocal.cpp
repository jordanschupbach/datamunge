/// @file newton_reciprocal.cpp
/// @brief C++ wrappers over the C reciprocal-Newton update (datamunge/algorithms/newton_reciprocal.h).
#include <datamunge/algorithms/newton_reciprocal.h>
#include <datamunge/algorithms/newton_reciprocal.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C step to the C++ struct.
NewtonReciprocalStep convert(const datamunge_algorithms_NewtonReciprocalStep& s) {
  return {s.before, s.product, s.factor, s.after, s.residual_before, s.residual_after};
}
} // namespace
NewtonReciprocalStep newton_reciprocal_step(double d, double x) {
  datamunge_algorithms_NewtonReciprocalStep s;
  base::check(datamunge_algorithms_newton_reciprocal_step(d, x, &s));
  return convert(s);
}
NewtonReciprocalTrace newton_reciprocal_trace(double d, double x, std::size_t n, std::size_t cap) {
  NewtonReciprocalTrace t;
  base::check(datamunge_algorithms_newton_reciprocal_trace_check(d, x, n, cap, &t.initial_residual));
  std::vector<datamunge_algorithms_NewtonReciprocalStep> c(n);
  base::check(datamunge_algorithms_newton_reciprocal_trace(d, x, n, cap, c.data(), &t.final, &t.initial_residual));
  t.denominator      = d;
  t.seed             = x;
  t.captured_entries = 4 + n;
  t.steps.reserve(n);
  for (auto& s : c)
    t.steps.push_back(convert(s));
  return t;
}
} // namespace datamunge::algorithms
