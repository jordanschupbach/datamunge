/// @file secant.cpp
/// @brief The secant method (wrapper over datamunge/algorithms/secant.h).
#include <datamunge/algorithms/secant.hpp>

#include <datamunge/algorithms/secant.h>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical unbracketed scalar iteration implementation.
namespace datamunge::algorithms {
namespace {
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(ctx))(x); });
}
/// @brief Run the C solver and convert its result.
SecantRun solve(const std::function<double(double)>& f, double x0, double x1, const SecantOptions& o, bool capture) {
  const datamunge_algorithms_SecantOptions co{o.max_iterations, o.tolerance, o.max_evaluations, o.max_trace_entries};
  datamunge_algorithms_SecantRun c{};
  base::check(datamunge_algorithms_secant_run(f ? &call : nullptr, const_cast<std::function<double(double)>*>(&f), x0,
                                              x1, &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_SecantRun* p;
    ~Guard() { datamunge_algorithms_SecantRun_free(p); }
  } guard{&c};
  SecantRun out;
  out.result               = {c.result.converged, c.result.root, c.result.iterations, c.result.residual};
  out.stop                 = static_cast<SecantStop>(c.stop);
  out.proposals            = c.proposals;
  out.function_evaluations = c.function_evaluations;
  out.evaluations.reserve(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i) out.evaluations.push_back({c.evaluations[i].x, c.evaluations[i].value});
  out.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    SecantStep e;
    e.previous               = s.previous;
    e.current                = s.current;
    e.f_previous             = s.f_previous;
    e.f_current              = s.f_current;
    e.normalized_denominator = s.normalized_denominator;
    e.proposal               = s.proposal;
    e.evaluated              = s.evaluated;
    e.value                  = s.value;
    out.steps.push_back(e);
  }
  return out;
}
} // namespace
SecantRun
secant_run(const std::function<double(double)>& f, double x0, double x1, const SecantOptions& o) {
  return solve(f, x0, x1, o, false);
}
SecantRun
secant_trace(const std::function<double(double)>& f, double x0, double x1, const SecantOptions& o) {
  return solve(f, x0, x1, o, true);
}
RootResult secant(const std::function<double(double)>& f, double x0, double x1, double tol, int n) {
  datamunge_algorithms_RootResult r{};
  base::check(datamunge_algorithms_secant(f ? &call : nullptr, const_cast<std::function<double(double)>*>(&f), x0, x1,
                                          tol, n, &r));
  return {r.converged, r.root, r.iterations, r.residual};
}
} // namespace datamunge::algorithms
