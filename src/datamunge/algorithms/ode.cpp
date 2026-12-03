/// @file ode.cpp
/// @brief Backward Euler and stability functions (wrapper over datamunge/algorithms/ode.h).

#include <datamunge/algorithms/ode.hpp>

#include <datamunge/algorithms/ode.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
static_assert(static_cast<int>(OdeMethod::ForwardEuler) == DATAMUNGE_ALGORITHMS_ODE_FORWARD_EULER &&
              static_cast<int>(OdeMethod::BackwardEuler) == DATAMUNGE_ALGORITHMS_ODE_BACKWARD_EULER &&
              static_cast<int>(OdeMethod::Trapezoidal) == DATAMUNGE_ALGORITHMS_ODE_TRAPEZOIDAL &&
              static_cast<int>(OdeMethod::RungeKutta4) == DATAMUNGE_ALGORITHMS_ODE_RUNGE_KUTTA4);
/// @brief Calls the borrowed OdeSystem from C. Extra derivative entries are ignored, as before;
///        a shorter derivative (formerly undefined behaviour) throws std::invalid_argument.
datamunge_status rhs(double t, const double* y, std::size_t dim, double* dydt, void* user) {
  return base::guard([&] {
    const auto d = (*static_cast<const OdeSystem*>(user))(t, std::vector<double>(y, y + dim));
    if (d.size() < dim) throw std::invalid_argument("ODE derivative dimension mismatch");
    std::copy_n(d.begin(), dim, dydt);
  });
}
/// @brief Borrow the system as C user data.
void* user(const OdeSystem& f) { return const_cast<void*>(static_cast<const void*>(&f)); }
/// @brief Copy a C solution into the C++ record.
OdeSolution solution(const datamunge_algorithms_OdeSolution& c) {
  OdeSolution s;
  s.t.assign(c.t, c.t + c.count);
  s.y.reserve(c.count);
  for (std::size_t i = 0; i < c.count; ++i) s.y.emplace_back(c.y + i * c.dim, c.y + (i + 1) * c.dim);
  return s;
}
} // namespace

OdeSolution backward_euler(
    const OdeSystem&    f,
    std::vector<double> y0,
    double              t0,
    double              t1,
    int                 steps,
    double              newton_tol,
    int                 newton_max_iter) {
  datamunge_algorithms_OdeSolution c{};
  base::check(datamunge_algorithms_backward_euler(&rhs, user(f), y0.data(), y0.size(), t0, t1, steps, newton_tol,
                                                  newton_max_iter, &c));
  const base::CBuffer<double> ct(c.t), cy(c.y);
  return solution(c);
}

AdaptiveOdeResult backward_euler_adaptive(
    const OdeSystem&    f,
    std::vector<double> y0,
    double              t0,
    double              t1,
    double              rtol,
    double              atol,
    double              h0,
    double              h_max) {
  datamunge_algorithms_AdaptiveOdeResult c{};
  base::check(datamunge_algorithms_backward_euler_adaptive(&rhs, user(f), y0.data(), y0.size(), t0, t1, rtol, atol, h0,
                                                           h_max, &c));
  struct Guard {
    datamunge_algorithms_AdaptiveOdeResult* p;
    ~Guard() { datamunge_algorithms_AdaptiveOdeResult_free(p); }
  } guard{&c};
  AdaptiveOdeResult out;
  out.solution = solution(c.solution);
  out.step_sizes.assign(c.step_sizes, c.step_sizes + c.step_count);
  out.accepted          = c.accepted;
  out.rejected          = c.rejected;
  out.f_evaluations     = c.f_evaluations;
  out.newton_iterations = c.newton_iterations;
  return out;
}

std::complex<double> stability_function(OdeMethod method, std::complex<double> z) {
  const auto r = datamunge_algorithms_stability_function(static_cast<datamunge_algorithms_OdeMethod>(method),
                                                         {z.real(), z.imag()});
  return {r.re, r.im};
}

} // namespace datamunge::algorithms
