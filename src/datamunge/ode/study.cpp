/// @file study.cpp
/// @brief Report-study wrappers over the C implementation (study.h).
#include <datamunge/ode/study.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/ode/study.hpp>

namespace datamunge::ode {
namespace {
/// @brief Owned C++ solution from a C solution (not released).
ODESolution convert(const datamunge_ode_ODESolution& s) {
  ODESolution out;
  out.t.assign(s.t, s.t + s.size);
  out.y.reserve(s.size);
  for (std::size_t i = 0; i < s.size; ++i)
    out.y.emplace_back(s.y + i * s.dimension, s.y + (i + 1) * s.dimension);
  out.steps_taken          = s.steps_taken;
  out.function_evaluations = s.function_evaluations;
  return out;
}
/// @brief Copy of @p n C values.
std::vector<double> values(const double* p, std::size_t n) { return std::vector<double>(p, p + n); }
} // namespace

std::vector<ODEAccuracyRow> ode_decay_comparison() {
  datamunge_ode_ODEAccuracyRow c[DATAMUNGE_ODE_DECAY_COMPARISON_ROWS];
  base::check(datamunge_ode_decay_comparison(c));
  struct Guard {
    datamunge_ode_ODEAccuracyRow* rows;
    ~Guard() { datamunge_ode_ODEAccuracyRows_free(rows, DATAMUNGE_ODE_DECAY_COMPARISON_ROWS); }
  } guard{c};
  std::vector<ODEAccuracyRow> rows;
  rows.reserve(DATAMUNGE_ODE_DECAY_COMPARISON_ROWS);
  for (const auto& r : c) {
    ODEAccuracyRow row;
    row.name           = r.name;
    row.options        = {static_cast<StepMethod>(r.options.method), r.options.multistep_order, r.options.step_size,
                          r.options.abs_tol, r.options.rel_tol, r.options.max_step};
    row.solution       = convert(r.solution);
    row.exact          = r.exact;
    row.absolute_error = r.absolute_error;
    rows.push_back(std::move(row));
  }
  return rows;
}
std::vector<ODEOrderRow> ode_decay_step_study() {
  datamunge_ode_ODEOrderRow c[DATAMUNGE_ODE_DECAY_STEP_ROWS];
  base::check(datamunge_ode_decay_step_study(c));
  std::vector<ODEOrderRow> rows;
  rows.reserve(DATAMUNGE_ODE_DECAY_STEP_ROWS);
  for (const auto& r : c)
    rows.push_back({r.step, r.euler_error, r.rk4_error, r.euler_steps, r.rk4_steps, r.euler_evaluations,
                    r.rk4_evaluations});
  return rows;
}
ODEOscillatorStudy ode_harmonic_study() {
  datamunge_ode_ODEOscillatorStudy c{};
  base::check(datamunge_ode_harmonic_study(&c));
  struct Guard {
    datamunge_ode_ODEOscillatorStudy* s;
    ~Guard() { datamunge_ode_ODEOscillatorStudy_free(s); }
  } guard{&c};
  const std::size_t  n = c.solution.size;
  ODEOscillatorStudy study;
  study.solution         = convert(c.solution);
  study.position         = values(c.position, n);
  study.velocity         = values(c.velocity, n);
  study.exact_position   = values(c.exact_position, n);
  study.exact_velocity   = values(c.exact_velocity, n);
  study.energy_drift     = values(c.energy_drift, n);
  study.final_energy     = c.final_energy;
  study.max_energy_drift = c.max_energy_drift;
  study.max_state_error  = c.max_state_error;
  return study;
}
ODELorenzStudy ode_lorenz_study() {
  datamunge_ode_ODELorenzStudy c{};
  base::check(datamunge_ode_lorenz_study(&c));
  struct Guard {
    datamunge_ode_ODELorenzStudy* s;
    ~Guard() { datamunge_ode_ODELorenzStudy_free(s); }
  } guard{&c};
  ODELorenzStudy study;
  study.solution = convert(c.solution);
  study.x        = values(c.x, c.solution.size);
  study.z        = values(c.z, c.solution.size);
  return study;
}
} // namespace datamunge::ode
