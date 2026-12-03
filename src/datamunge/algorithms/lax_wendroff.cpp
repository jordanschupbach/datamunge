/// @file lax_wendroff.cpp
/// @brief C++ API over the C Lax-Wendroff kernels (datamunge/algorithms/lax_wendroff.h).
#include <datamunge/algorithms/lax_wendroff.h>
#include <datamunge/algorithms/lax_wendroff.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
LaxWendroffAnalysis convert(const datamunge_algorithms_LaxWendroffAnalysis& a) {
  LaxWendroffAnalysis out;
  out.values.assign(a.values, a.values + a.value_count);
  out.courant        = a.courant;
  out.allow_unstable = a.allow_unstable;
  const auto& w      = a.work;
  out.work = {w.steps, w.cell_updates, w.stencil_reads, w.general_updates, w.exact_copies, w.widened_updates,
              w.diagnostics_cells};
  return out;
}
} // namespace
std::complex<double> lax_wendroff_amplification(double courant, double angle) {
  double re = 0, im = 0;
  base::check(datamunge_algorithms_lax_wendroff_amplification(courant, angle, &re, &im));
  return {re, im};
}
std::vector<double>
lax_wendroff_advection(const std::vector<double>& u0, double a, double dx, double dt, int nsteps) {
  return lax_wendroff_analyze(u0, a, dx, dt, nsteps, false).values;
}
LaxWendroffAnalysis lax_wendroff_analyze(
    const std::vector<double>& u0,
    double                     a,
    double                     dx,
    double                     dt,
    int                        nsteps,
    bool                       allow_unstable) {
  datamunge_algorithms_LaxWendroffAnalysis r{};
  base::check(
      datamunge_algorithms_lax_wendroff_analyze(u0.data(), u0.size(), a, dx, dt, nsteps, allow_unstable, &r));
  struct Owner {
    datamunge_algorithms_LaxWendroffAnalysis* p;
    ~Owner() { datamunge_algorithms_LaxWendroffAnalysis_free(p); }
  } owner{&r};
  return convert(r);
}
LaxWendroffTrace lax_wendroff_trace(
    const std::vector<double>& u0,
    double                     a,
    double                     dx,
    double                     dt,
    int                        nsteps,
    bool                       allow_unstable,
    std::size_t                max_entries) {
  datamunge_algorithms_LaxWendroffTrace t{};
  base::check(datamunge_algorithms_lax_wendroff_trace(
      u0.data(), u0.size(), a, dx, dt, nsteps, allow_unstable, max_entries, &t));
  struct Owner {
    datamunge_algorithms_LaxWendroffTrace* p;
    ~Owner() { datamunge_algorithms_LaxWendroffTrace_free(p); }
  } owner{&t};
  LaxWendroffTrace out;
  out.speed         = t.speed;
  out.spacing       = t.spacing;
  out.timestep      = t.timestep;
  out.analysis      = convert(t.analysis);
  const std::size_t n = t.analysis.value_count;
  out.states.reserve(t.state_count);
  out.diagnostics.reserve(t.state_count);
  for (std::size_t s = 0; s < t.state_count; ++s) {
    out.states.emplace_back(t.states + s * n, t.states + (s + 1) * n);
    const auto& d = t.diagnostics[s];
    out.diagnostics.push_back({d.completed_steps, d.time, d.mass, d.l2_norm, d.minimum, d.maximum});
  }
  out.cells.reserve(t.cell_count);
  for (std::size_t i = 0; i < t.cell_count; ++i) {
    const auto&     c = t.cells[i];
    LaxWendroffCell cell;
    cell.step           = c.step;
    cell.index          = c.index;
    cell.left_index     = c.left_index;
    cell.right_index    = c.right_index;
    cell.left           = c.left;
    cell.center         = c.center;
    cell.right          = c.right;
    cell.advective_term = c.advective_term;
    cell.diffusive_term = c.diffusive_term;
    cell.value          = c.value;
    cell.kind           = static_cast<LaxWendroffCellKind>(c.kind);
    cell.widened        = c.widened;
    out.cells.push_back(cell);
  }
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
