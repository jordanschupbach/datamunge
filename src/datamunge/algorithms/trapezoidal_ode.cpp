/// @file trapezoidal_ode.cpp
/// @brief C++ wrapper over the C implicit trapezoidal integrator (trapezoidal_ode.h).
#include <datamunge/algorithms/trapezoidal_ode.h>
#include <datamunge/algorithms/trapezoidal_ode.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Private callback trampoline and conversion.
namespace {
/// @brief Calls the borrowed std::function from C, capturing its exceptions.
datamunge_status rhs(void* user, double t, double y, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double, double)>*>(user))(t, y); });
}
/// @brief Run the C kernel and convert its result.
TrapezoidRun execute(
    const std::function<double(double, double)>& f,
    double                                       y0,
    double                                       t0,
    double                                       t1,
    int                                          count,
    const TrapezoidOptions&                      o,
    bool                                         capture) {
  datamunge_algorithms_TrapezoidRun c{};
  base::check(datamunge_algorithms_trapezoidal_ode_run(
      f ? rhs : nullptr, const_cast<void*>(static_cast<const void*>(&f)), y0, t0, t1, count,
      {o.max_newton_iterations, o.absolute_tolerance, o.relative_tolerance, o.max_steps,
       o.max_evaluations, o.max_records},
      capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_TrapezoidRun* p;
    ~Free() { datamunge_algorithms_TrapezoidRun_free(p); }
  } guard{&c};
  TrapezoidRun r;
  r.trajectory.reserve(c.trajectory_size);
  for (std::size_t i = 0; i < c.trajectory_size; ++i)
    r.trajectory.emplace_back(c.trajectory[i].t, c.trajectory[i].y);
  r.converged       = c.converged != 0;
  r.stop            = c.stop;
  r.completed_steps = c.completed_steps;
  r.evaluations     = c.evaluations;
  r.newton_updates  = c.newton_updates;
  r.steps.reserve(c.steps_size);
  for (std::size_t i = 0; i < c.steps_size; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.time_before, s.time_after, s.previous, s.rhs_before, s.predictor,
                       s.candidate, s.residual, s.iterations, s.converged != 0});
  }
  r.newton.reserve(c.newton_size);
  for (std::size_t i = 0; i < c.newton_size; ++i) {
    const auto& e = c.newton[i];
    r.newton.push_back({e.step, e.iteration, e.guess, e.residual, e.perturbation, e.perturbed_rhs,
                        e.derivative, e.corrected != 0, e.next, e.residual_after});
  }
  return r;
}
} // namespace
TrapezoidRun trapezoidal_ode_run(
    const std::function<double(double, double)>& f,
    double                                       y0,
    double                                       t0,
    double                                       t1,
    int                                          steps,
    const TrapezoidOptions&                      options) {
  return execute(f, y0, t0, t1, steps, options, false);
}
TrapezoidRun trapezoidal_ode_trace(
    const std::function<double(double, double)>& f,
    double                                       y0,
    double                                       t0,
    double                                       t1,
    int                                          steps,
    const TrapezoidOptions&                      options) {
  return execute(f, y0, t0, t1, steps, options, true);
}
std::vector<std::pair<double, double>> trapezoidal_ode(
    const std::function<double(double, double)>& f,
    double                                       y0,
    double                                       t0,
    double                                       t1,
    int                                          steps) {
  auto r = trapezoidal_ode_run(f, y0, t0, t1, steps);
  if (!r.converged)
    throw std::runtime_error("trapezoidal unresolved step: " + r.stop);
  return r.trajectory;
}
} // namespace datamunge::algorithms
