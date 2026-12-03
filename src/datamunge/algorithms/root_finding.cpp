/// @file root_finding.cpp
/// @brief False position, plain or Illinois (wrapper over datamunge/algorithms/root_finding.h).
#include <datamunge/algorithms/root_finding.hpp>

#include <datamunge/algorithms/root_finding.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
static_assert(static_cast<int>(FalsePositionPolicy::Plain) == DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN &&
              static_cast<int>(FalsePositionPolicy::Illinois) == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS);
static_assert(static_cast<int>(FalsePositionStop::NoBracket) == DATAMUNGE_ALGORITHMS_FALSE_POSITION_NO_BRACKET &&
              static_cast<int>(FalsePositionStop::IterationLimit) ==
                  DATAMUNGE_ALGORITHMS_FALSE_POSITION_ITERATION_LIMIT);
using Fn = std::function<double(double)>;
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const Fn*>(ctx))(x); });
}
/// @brief The C callback, or null for an empty function (rejected by C).
datamunge_algorithms_FalsePositionFunction fn(const Fn& f) { return f ? &call : nullptr; }
/// @brief Borrow the callable as C context.
void* ctx(const Fn& f) { return const_cast<Fn*>(&f); }
/// @brief Convert options.
datamunge_algorithms_FalsePositionOptions copt(const FalsePositionOptions& o) {
  return {static_cast<datamunge_algorithms_FalsePositionPolicy>(o.policy), o.residual_tolerance, o.x_tolerance,
          o.max_iterations};
}
/// @brief Convert a C root result.
RootResult root(const datamunge_algorithms_RootResult& r) { return {r.converged, r.root, r.iterations, r.residual}; }
/// @brief Convert a C outcome.
FalsePositionOutcome outcome(const datamunge_algorithms_FalsePositionOutcome& c) {
  FalsePositionOutcome o;
  o.result                 = root(c.result);
  o.stop                   = static_cast<FalsePositionStop>(c.stop);
  o.evaluations            = c.evaluations;
  o.guarded_interpolations = c.guarded_interpolations;
  o.weight_halvings        = c.weight_halvings;
  o.a                      = c.a;
  o.b                      = c.b;
  o.f_a                    = c.f_a;
  o.f_b                    = c.f_b;
  o.weight_a               = c.weight_a;
  o.weight_b               = c.weight_b;
  o.radius                 = c.radius;
  return o;
}
} // namespace

std::string_view false_position_policy_name(FalsePositionPolicy policy) noexcept {
  return datamunge_algorithms_false_position_policy_name(
      static_cast<datamunge_algorithms_FalsePositionPolicy>(policy));
}
std::string_view false_position_stop_name(FalsePositionStop stop) noexcept {
  return datamunge_algorithms_false_position_stop_name(static_cast<datamunge_algorithms_FalsePositionStop>(stop));
}
RootResult false_position(
    const std::function<double(double)>& f,
    double                               a,
    double                               b,
    double                               tol,
    int                                  max_iter) {
  datamunge_algorithms_RootResult r{};
  base::check(datamunge_algorithms_false_position(fn(f), ctx(f), a, b, tol, max_iter, &r));
  return root(r);
}
FalsePositionOutcome false_position_work(
    const std::function<double(double)>& f,
    double                               a,
    double                               b,
    const FalsePositionOptions&          options) {
  const auto o = copt(options);
  datamunge_algorithms_FalsePositionOutcome c{};
  base::check(datamunge_algorithms_false_position_work(fn(f), ctx(f), a, b, &o, &c));
  return outcome(c);
}
FalsePositionTrace false_position_trace(
    const std::function<double(double)>& f,
    double                               a,
    double                               b,
    const FalsePositionOptions&          options,
    std::size_t                          max_entries) {
  const auto o = copt(options);
  datamunge_algorithms_FalsePositionTrace c{};
  base::check(datamunge_algorithms_false_position_trace(fn(f), ctx(f), a, b, &o, max_entries, &c));
  struct Guard {
    datamunge_algorithms_FalsePositionTrace* p;
    ~Guard() { datamunge_algorithms_FalsePositionTrace_free(p); }
  } guard{&c};
  FalsePositionTrace t;
  t.outcome = outcome(c.outcome);
  t.evaluations.reserve(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i)
    t.evaluations.push_back({c.evaluations[i].role, c.evaluations[i].coordinate, c.evaluations[i].value});
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.a, s.b, s.f_a, s.f_b, s.weight_a, s.weight_b, s.estimate, s.f_estimate, s.radius, s.replaced,
                       s.damped, s.guarded});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
