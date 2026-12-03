/// @file nth_root.cpp
/// @brief C++ wrappers over the C n-th root producer (datamunge/algorithms/nth_root.h).
#include <cmath>
#include <datamunge/algorithms/nth_root.h>
#include <datamunge/algorithms/nth_root.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C++ options to C.
datamunge_algorithms_NthRootOptions c_options(const NthRootOptions& o) {
  return {o.max_iterations, o.relative_tolerance, o.max_trace_entries};
}
/// @brief C run to the C++ struct.
NthRootRun convert(const datamunge_algorithms_NthRootRun& c) {
  NthRootRun r;
  r.value                 = c.value;
  r.initial               = c.initial;
  r.mantissa              = c.mantissa;
  r.exponent              = c.exponent;
  r.updates               = c.updates;
  r.power_multiplications = c.power_multiplications;
  r.widened_updates       = c.widened_updates;
  r.log_ratio_updates     = c.log_ratio_updates;
  r.log_seed              = c.log_seed;
  r.converged             = c.converged;
  r.identity_shortcut     = c.identity_shortcut;
  r.zero_shortcut         = c.zero_shortcut;
  return r;
}
} // namespace
double nth_root(double a, int n) {
  return nth_root_run(a, n, {}).value;
}
NthRootRun nth_root_run(double a, int n, NthRootOptions options) {
  datamunge_algorithms_NthRootRun r{};
  base::check(datamunge_algorithms_nth_root_run(a, n, c_options(options), &r));
  return convert(r);
}
NthRootTrace nth_root_trace(double a, int n, NthRootOptions options) {
  datamunge_algorithms_NthRootTrace c{};
  base::check(datamunge_algorithms_nth_root_trace(a, n, c_options(options), &c));
  struct Owner {
    datamunge_algorithms_NthRootTrace* p;
    ~Owner() { datamunge_algorithms_NthRootTrace_free(p); }
  } owner{&c};
  NthRootTrace t;
  t.radicand = a;
  t.degree   = n;
  t.options  = options;
  t.run      = convert(c.run);
  t.steps.reserve(c.run.updates);
  for (std::size_t i = 0; i < c.run.updates; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.before, s.power, s.power_available, s.ratio, s.after, s.relative_change,
                       s.power_multiplications, s.widened, s.log_ratio});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
NthRootStudy nth_root_demo_study(NthRootOptions options) {
  NthRootStudy s;
  s.trace     = nth_root_trace(50, 3, options);
  s.reference = std::cbrt(50.);
  s.indices.push_back(0);
  s.values.push_back(s.trace.run.initial);
  s.reference_errors.push_back(std::abs(s.trace.run.initial - s.reference));
  for (auto& step : s.trace.steps) {
    s.indices.push_back(s.values.size());
    s.values.push_back(step.after);
    s.reference_errors.push_back(std::abs(step.after - s.reference));
  }
  return s;
}
} // namespace datamunge::algorithms
