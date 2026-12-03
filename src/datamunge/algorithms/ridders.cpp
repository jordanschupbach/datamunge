/// @file ridders.cpp
/// @brief Ridders' method (wrapper over datamunge/algorithms/ridders.h).
#include <datamunge/algorithms/ridders.hpp>

#include <datamunge/algorithms/ridders.h>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical finite scalar bracket implementation.
namespace datamunge::algorithms {
namespace {
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(ctx))(x); });
}
/// @brief Run the C solver and convert its result.
RiddersRun solve(const std::function<double(double)>& f, double a, double b, const RiddersOptions& o, bool capture) {
  const datamunge_algorithms_RiddersOptions co{o.max_iterations, o.residual_tolerance, o.x_tolerance,
                                               o.max_evaluations, o.max_trace_entries};
  datamunge_algorithms_RiddersRun c{};
  base::check(datamunge_algorithms_ridders_run(f ? &call : nullptr, const_cast<std::function<double(double)>*>(&f),
                                               a, b, &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_RiddersRun* p;
    ~Guard() { datamunge_algorithms_RiddersRun_free(p); }
  } guard{&c};
  RiddersRun out;
  out.result               = {c.result.converged, c.result.root, c.result.iterations, c.result.residual};
  out.stop                 = static_cast<RiddersStop>(c.stop);
  out.bracketed            = c.bracketed;
  out.lower                = c.lower;
  out.upper                = c.upper;
  out.function_evaluations = c.function_evaluations;
  out.evaluations.reserve(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i) out.evaluations.push_back({c.evaluations[i].x, c.evaluations[i].value});
  out.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    RiddersStep e;
    e.a                    = s.a;
    e.b                    = s.b;
    e.fa                   = s.fa;
    e.fb                   = s.fb;
    e.midpoint             = s.midpoint;
    e.midpoint_value       = s.midpoint_value;
    e.normalized_radicand  = s.normalized_radicand;
    e.candidate            = s.candidate;
    e.candidate_value      = s.candidate_value;
    e.correction_evaluated = s.correction_evaluated;
    e.safeguarded          = s.safeguarded;
    e.a_after              = s.a_after;
    e.b_after              = s.b_after;
    out.steps.push_back(e);
  }
  return out;
}
} // namespace
RiddersRun
ridders_run(const std::function<double(double)>& f, double a, double b, const RiddersOptions& o) {
  return solve(f, a, b, o, false);
}
RiddersRun
ridders_trace(const std::function<double(double)>& f, double a, double b, const RiddersOptions& o) {
  return solve(f, a, b, o, true);
}
RootResult ridders(const std::function<double(double)>& f, double a, double b, double tol, int n) {
  datamunge_algorithms_RootResult r{};
  base::check(datamunge_algorithms_ridders(f ? &call : nullptr, const_cast<std::function<double(double)>*>(&f), a, b,
                                           tol, n, &r));
  return {r.converged, r.root, r.iterations, r.residual};
}
} // namespace datamunge::algorithms
