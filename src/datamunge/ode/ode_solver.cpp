/// @file ode_solver.cpp
/// @brief ODESolver wrapper over the C implementation (ode_solver.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/ode/ode_solver.h>
#include <datamunge/ode/ode_solver.hpp>
namespace datamunge::ode {
/// @brief Conversions between the C++ API and the C structures.
namespace {
/// @brief C controls from the C++ options.
datamunge_ode_ODEOptions c_options(const ODEOptions& o) noexcept {
  return {static_cast<int>(o.method), o.multistep_order, o.step_size, o.abs_tol, o.rel_tol, o.max_step};
}
/// @brief C quotas from the C++ limits.
datamunge_ode_ODEExecutionLimits c_limits(const ODEExecutionLimits& l) noexcept {
  return {l.max_attempts, l.max_evaluations, l.max_solution_entries, l.max_trace_entries};
}
/// @brief Row @p i of a row-major matrix with @p d columns.
std::vector<double> row(const double* data, std::size_t i, std::size_t d) {
  return std::vector<double>(data + i * d, data + (i + 1) * d);
}
/// @brief Owned C++ solution from a C solution (not released).
ODESolution convert(const datamunge_ode_ODESolution& s) {
  ODESolution out;
  out.t.assign(s.t, s.t + s.size);
  out.y.reserve(s.size);
  for (std::size_t i = 0; i < s.size; ++i)
    out.y.push_back(row(s.y, i, s.dimension));
  out.steps_taken          = s.steps_taken;
  out.function_evaluations = s.function_evaluations;
  return out;
}
/// @brief Owned C++ trace from a C trace (not released).
ODETrace convert(const datamunge_ode_ODETrace& c) {
  const std::size_t d = c.dimension;
  ODETrace          t;
  t.options  = {static_cast<StepMethod>(c.options.method), c.options.multistep_order, c.options.step_size,
                c.options.abs_tol, c.options.rel_tol, c.options.max_step};
  t.limits   = {c.limits.max_attempts, c.limits.max_evaluations, c.limits.max_solution_entries,
                c.limits.max_trace_entries};
  t.initial_state.assign(c.initial_state, c.initial_state + d);
  t.start    = c.start;
  t.end      = c.end;
  t.solution = convert(c.solution);
  t.evaluations.resize(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i) {
    t.evaluations[i].time       = c.evaluation_time[i];
    t.evaluations[i].state      = row(c.evaluation_state, i, d);
    t.evaluations[i].derivative = row(c.evaluation_derivative, i, d);
  }
  t.attempts.resize(c.attempt_count);
  for (std::size_t i = 0; i < c.attempt_count; ++i) {
    const auto& a = c.attempts[i];
    auto&       o = t.attempts[i];
    o.kind             = static_cast<ODEAttemptKind>(a.kind);
    o.time_before      = a.time_before;
    o.step             = a.step;
    o.before           = row(c.attempt_before, i, d);
    o.proposed         = row(c.attempt_proposed, i, d);
    o.time_after       = a.time_after;
    o.error_norm       = a.error_norm;
    o.error_widened    = a.error_widened != 0;
    o.accepted         = a.accepted != 0;
    o.evaluation_begin = a.evaluation_begin;
    o.evaluation_end   = a.evaluation_end;
  }
  t.captured_entries = c.captured_entries;
  return t;
}
/// @brief C callback table over a C++ RHS for one solve.
struct Bridge {
  RHS&                rhs;    ///< Borrowed derivative.
  std::vector<double> state;  ///< Reused copy of the stage state.
  std::vector<double> result; ///< Last derivative, kept alive for the C code.
  /// @brief Trampoline: runs rhs.evaluate under base::guard.
  static datamunge_status call(void* self, double t, const double* y, std::size_t n, const double** out,
                               std::size_t* size) {
    auto& b = *static_cast<Bridge*>(self);
    return base::guard([&] {
      b.state.assign(y, y + n);
      b.result = b.rhs.evaluate(t, b.state);
      *out     = b.result.data();
      *size    = b.result.size();
    });
  }
  /// @brief The C table.
  datamunge_ode_RHS table() noexcept { return {this, &call}; }
};
/// @brief Releases a C solution on scope exit.
struct SolutionGuard {
  datamunge_ode_ODESolution* s; ///< Owned C solution.
  ~SolutionGuard() { datamunge_ode_ODESolution_free(s); }
};
/// @brief Releases a C trace on scope exit.
struct TraceGuard {
  datamunge_ode_ODETrace* t; ///< Owned C trace.
  ~TraceGuard() { datamunge_ode_ODETrace_free(t); }
};
/// @brief Solve over a C++ callback.
ODESolution run(RHS& rhs, const std::vector<double>& y0, double start, double end, const ODEOptions& options,
                const ODEExecutionLimits& limits) {
  Bridge                    bridge{rhs, {}, {}};
  const auto                table = bridge.table();
  const auto                o     = c_options(options);
  const auto                l     = c_limits(limits);
  datamunge_ode_ODESolution s{};
  base::check(datamunge_ode_ODESolver_solve(&o, &table, y0.data(), y0.size(), start, end, &l, &s));
  SolutionGuard guard{&s};
  return convert(s);
}
/// @brief Trace over a C++ callback.
ODETrace run_trace(RHS& rhs, const std::vector<double>& y0, double start, double end, const ODEOptions& options,
                   const ODEExecutionLimits& limits) {
  Bridge                 bridge{rhs, {}, {}};
  const auto             table = bridge.table();
  const auto             o     = c_options(options);
  const auto             l     = c_limits(limits);
  datamunge_ode_ODETrace t{};
  base::check(datamunge_ode_ODESolver_trace(&o, &table, y0.data(), y0.size(), start, end, &l, &t));
  TraceGuard guard{&t};
  return convert(t);
}
} // namespace
ODESolver::ODESolver(ODEOptions options) : options_(options) {
  const auto o = c_options(options_);
  base::check(datamunge_ode_ODEOptions_validate(&o));
}
ODESolution ODESolver::solve(RHS& rhs, const std::vector<double>& y0, double start, double end) const {
  return run(rhs, y0, start, end, options_, {});
}
ODESolution ODESolver::solve_with_limits(
    RHS&                       rhs,
    const std::vector<double>& y0,
    double                     start,
    double                     end,
    ODEExecutionLimits         limits) const {
  return run(rhs, y0, start, end, options_, limits);
}
ODETrace ODESolver::trace(
    RHS&                       rhs,
    const std::vector<double>& y0,
    double                     start,
    double                     end,
    ODEExecutionLimits         limits) const {
  return run_trace(rhs, y0, start, end, options_, limits);
}
ODESolution ODESolver::solve_builtin(
    const std::string&         system,
    const std::vector<double>& params,
    const std::vector<double>& y0,
    double                     start,
    double                     end) const {
  return solve_builtin_with_limits(system, params, y0, start, end, {});
}
ODESolution ODESolver::solve_builtin_with_limits(
    const std::string&         system,
    const std::vector<double>& params,
    const std::vector<double>& y0,
    double                     start,
    double                     end,
    ODEExecutionLimits         limits) const {
  const auto                o = c_options(options_);
  const auto                l = c_limits(limits);
  datamunge_ode_ODESolution s{};
  base::check(datamunge_ode_ODESolver_solve_builtin(&o, system.data(), system.size(), params.data(), params.size(),
                                                    y0.data(), y0.size(), start, end, &l, &s));
  SolutionGuard guard{&s};
  return convert(s);
}
ODETrace ODESolver::trace_builtin(
    const std::string&         system,
    const std::vector<double>& params,
    const std::vector<double>& y0,
    double                     start,
    double                     end,
    ODEExecutionLimits         limits) const {
  const auto             o = c_options(options_);
  const auto             l = c_limits(limits);
  datamunge_ode_ODETrace t{};
  base::check(datamunge_ode_ODESolver_trace_builtin(&o, system.data(), system.size(), params.data(), params.size(),
                                                    y0.data(), y0.size(), start, end, &l, &t));
  TraceGuard guard{&t};
  return convert(t);
}
} // namespace datamunge::ode
