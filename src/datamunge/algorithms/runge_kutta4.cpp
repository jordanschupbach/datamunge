/// @file runge_kutta4.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/runge_kutta4.h).
#include <datamunge/algorithms/runge_kutta4.h>
#include <datamunge/algorithms/runge_kutta4.hpp>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
#include <stdexcept>
#include <utility>
/// @brief Canonical classical RK4 implementation.
namespace datamunge::algorithms {
/// @brief Helpers for runge_kutta4.cpp.
namespace {
/// @brief Calls the borrowed OdeSystem from C, checking the derivative shape.
/// @param t Time.
/// @param y State of @p dim values.
/// @param dim State dimension.
/// @param dydt Receives the derivative.
/// @param user The OdeSystem.
/// @return The callback status.
datamunge_status rhs(double t, const double* y, std::size_t dim, double* dydt, void* user) {
  return base::guard([&] {
    const auto value = (*static_cast<const OdeSystem*>(user))(t, std::vector<double>(y, y + dim));
    if (value.size() != dim)
      throw std::invalid_argument("RK4: derivative shape");
    std::copy(value.begin(), value.end(), dydt);
  });
}
/// @brief Runs the C integrator and converts (and releases) its run.
/// @param f Borrowed callback.
/// @param y Initial state.
/// @param t0 Initial time.
/// @param t1 Final time.
/// @param n Step count.
/// @param o Caps.
/// @param capture Whether to capture stages.
/// @return Owned C++ run.
RK4Run
solve(const OdeSystem& f, const std::vector<double>& y, double t0, double t1, int n, const RK4Options& o, bool capture) {
  struct Owner {
    datamunge_algorithms_RK4Run c{};
    ~Owner() { datamunge_algorithms_RK4Run_free(&c); }
  } owner;
  const datamunge_algorithms_RK4Options co{
      o.max_steps, o.max_dimension, o.max_solution_entries, o.max_trace_entries};
  void* user = const_cast<void*>(static_cast<const void*>(&f));
  base::check(
      (capture ? datamunge_algorithms_runge_kutta4_trace : datamunge_algorithms_runge_kutta4_run)(
          f ? rhs : nullptr, user, y.data(), y.size(), t0, t1, n, co, &owner.c));
  const auto& c = owner.c;
  const auto  d = c.solution.dim;
  RK4Run      out;
  out.step_size = c.step_size;
  out.solution.t.assign(c.solution.t, c.solution.t + c.solution.count);
  out.solution.y.reserve(c.solution.count);
  for (std::size_t i = 0; i < c.solution.count; ++i)
    out.solution.y.emplace_back(c.solution.y + i * d, c.solution.y + (i + 1) * d);
  out.rhs_calls      = c.rhs_calls;
  out.scalar_updates = c.scalar_updates;
  out.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto&   s = c.steps[k];
    const double* v = c.step_values + k * 9 * d;
    const auto    part = [&](std::size_t p) { return std::vector<double>(v + p * d, v + (p + 1) * d); };
    out.steps.push_back({s.index,
                         s.time,
                         s.midpoint_time,
                         s.endpoint_time,
                         part(0),
                         part(1),
                         part(2),
                         part(3),
                         part(4),
                         part(5),
                         part(6),
                         part(7),
                         part(8)});
  }
  return out;
}
} // namespace
RK4Run runge_kutta4_run(
    const OdeSystem&    f,
    std::vector<double> y,
    double              t0,
    double              t1,
    int                 n,
    const RK4Options&   o) {
  return solve(f, y, t0, t1, n, o, false);
}
RK4Run runge_kutta4_trace(
    const OdeSystem&    f,
    std::vector<double> y,
    double              t0,
    double              t1,
    int                 n,
    const RK4Options&   o) {
  return solve(f, y, t0, t1, n, o, true);
}
OdeSolution runge_kutta4(const OdeSystem& f, std::vector<double> y, double t0, double t1, int n) {
  return solve(f, y, t0, t1, n, {}, false).solution;
}
} // namespace datamunge::algorithms
