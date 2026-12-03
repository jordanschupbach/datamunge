/// @file newton_raphson.cpp
/// @brief C++ wrapper over the C Newton-Raphson producer (newton_raphson.h).
#include <cmath>
#include <datamunge/algorithms/newton_raphson.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Fn = std::function<double(double)>;
/// @brief The two borrowed callbacks.
struct Callbacks {
  const Fn* f;  ///< Function.
  const Fn* df; ///< Derivative.
};
/// @brief Trampoline calling member @p M of the Callbacks context.
template <const Fn* Callbacks::*M>
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*(static_cast<Callbacks*>(ctx)->*M))(x); });
}
/// @brief Converts a C run.
NewtonRaphsonRun convert(const datamunge_algorithms_NewtonRaphsonRun& r) {
  NewtonRaphsonRun out;
  out.result           = {r.result.converged, r.result.root, r.result.iterations, r.result.residual};
  out.stop             = static_cast<NewtonRaphsonStop>(r.stop);
  out.function_calls   = r.function_calls;
  out.derivative_calls = r.derivative_calls;
  out.inspections      = r.inspections;
  out.updates          = r.updates;
  return out;
}
} // namespace
std::string_view newton_raphson_stop_name(NewtonRaphsonStop stop) noexcept {
  return datamunge_algorithms_newton_raphson_stop_name(static_cast<datamunge_algorithms_NewtonRaphsonStop>(stop));
}
RootResult newton_raphson(const Fn& f, const Fn& df, double x, double tol, int max_iter) {
  return newton_raphson_run(f, df, x, tol, max_iter).result;
}
NewtonRaphsonRun newton_raphson_run(const Fn& f, const Fn& df, double x, double tol, int max_iter) {
  Callbacks cb{&f, &df};
  datamunge_algorithms_NewtonRaphsonRun r{};
  base::check(datamunge_algorithms_newton_raphson_run(f ? &call<&Callbacks::f> : nullptr,
                                                      df ? &call<&Callbacks::df> : nullptr, &cb, x, tol, max_iter,
                                                      &r));
  return convert(r);
}
NewtonRaphsonTrace newton_raphson_trace(const Fn& f, const Fn& df, double x, double tol, int max_iter,
                                        std::size_t cap) {
  Callbacks cb{&f, &df};
  datamunge_algorithms_NewtonRaphsonTrace c{};
  base::check(datamunge_algorithms_newton_raphson_trace(f ? &call<&Callbacks::f> : nullptr,
                                                        df ? &call<&Callbacks::df> : nullptr, &cb, x, tol, max_iter,
                                                        cap, &c));
  base::CBuffer<datamunge_algorithms_NewtonRaphsonEvaluation> hold_e(c.evaluations);
  base::CBuffer<datamunge_algorithms_NewtonRaphsonStep> hold_s(c.steps);
  NewtonRaphsonTrace t;
  t.initial        = c.initial;
  t.tolerance      = c.tolerance;
  t.max_iterations = c.max_iterations;
  t.run            = convert(c.run);
  t.evaluations.reserve(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i)
    t.evaluations.push_back({c.evaluations[i].x, c.evaluations[i].value, c.evaluations[i].derivative});
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back(
        {s.x, s.fx, s.derivative, s.correction, s.next, s.derivative_evaluated, s.updated, s.at_limit});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
NewtonRaphsonSquareStudy newton_raphson_square_study(double x, double tol, int budget) {
  NewtonRaphsonSquareStudy s;
  s.trace = newton_raphson_trace(
      [](double v) { return v * v - 2; }, [](double v) { return 2 * v; }, x, tol, budget);
  s.reference = std::sqrt(2.);
  for (int i = 0; i <= 50; ++i) {
    double v = 1.15 + i / 50.;
    s.curve_x.push_back(v);
    s.curve_y.push_back(v * v - 2);
  }
  for (auto& step : s.trace.steps) {
    s.indices.push_back(s.states.size());
    s.states.push_back(step.x);
    s.values.push_back(step.fx);
    s.reference_errors.push_back(std::abs(step.x - s.reference));
    if (step.updated) {
      s.tangent_x.push_back(step.x);
      s.tangent_y.push_back(step.fx);
      s.tangent_next.push_back(step.next);
    }
  }
  return s;
}
} // namespace datamunge::algorithms
