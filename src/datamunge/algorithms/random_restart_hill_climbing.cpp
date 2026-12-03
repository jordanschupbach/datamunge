/// @file random_restart_hill_climbing.cpp
/// @brief C++ API over the C hill climber (datamunge/algorithms/random_restart_hill_climbing.h).
#include <datamunge/algorithms/random_restart_hill_climbing.h>
#include <datamunge/algorithms/random_restart_hill_climbing.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical derivative-free search implementation.
namespace datamunge::algorithms {
namespace {
/// @brief C trampoline over a borrowed HillObjective; exceptions are carried by base::guard().
/// @param ctx The HillObjective.
/// @param x Point.
/// @param d Dimension.
/// @param out Receives the value.
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception pending.
datamunge_status call_objective(void* ctx, const double* x, std::size_t d, double* out) {
  return base::guard([&] { *out = (*static_cast<const HillObjective*>(ctx))(std::vector<double>(x, x + d)); });
}
/// @brief Runs the C producer and converts its result.
/// @param f Borrowed synchronous objective.
/// @param lo Lower bounds.
/// @param hi Upper bounds.
/// @param o Execution policy.
/// @param capture Retain actual initial/proposal records.
/// @return Owned best visited state and selected work.
HillClimbRun solve(
    const HillObjective&       f,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const HillClimbOptions&    o,
    bool                       capture) {
  if (hi.size() != lo.size())
    throw std::invalid_argument("hill climb: invalid domain/callback/step");
  const datamunge_algorithms_HillClimbOptions c{o.restarts,        o.seed,
                                                o.step_fraction,   o.minimum_step,
                                                o.max_evaluations, o.max_trace_entries,
                                                o.max_restarts,    o.max_dimensions};
  datamunge_algorithms_HillClimbRun r{};
  base::check(datamunge_algorithms_hill_climb(f ? call_objective : nullptr,
                                              const_cast<HillObjective*>(&f), lo.data(), hi.data(), lo.size(), &c,
                                              capture, &r));
  struct Owner {
    datamunge_algorithms_HillClimbRun* p;
    ~Owner() { datamunge_algorithms_HillClimbRun_free(p); }
  } owner{&r};
  const std::size_t d = r.dimension;
  HillClimbRun      out;
  if (r.found)
    out.best = {std::vector<double>(r.best_x, r.best_x + d), r.best_value};
  out.found       = r.found;
  out.evaluations = r.evaluations;
  out.proposals   = r.proposals;
  out.accepted    = r.accepted;
  out.shrinks     = r.shrinks;
  out.steps.reserve(r.step_count);
  for (std::size_t k = 0; k < r.step_count; ++k) {
    const auto&   s = r.steps[k];
    const double* p = r.step_points + s.values_offset;
    out.steps.push_back({s.restart, s.coordinate, s.step, s.initial, s.evaluated, s.accepted,
                         std::vector<double>(p, p + d), std::vector<double>(p + d, p + 2 * d),
                         std::vector<double>(p + 2 * d, p + 3 * d), s.value_before, s.candidate_value,
                         s.value_after});
  }
  return out;
}
} // namespace
HillClimbRun hill_climb_run(
    const HillObjective&       f,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const HillClimbOptions&    o) {
  return solve(f, lo, hi, o, false);
}
HillClimbRun hill_climb_trace(
    const HillObjective&       f,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const HillClimbOptions&    o) {
  return solve(f, lo, hi, o, true);
}
double hill_wave_objective(const std::vector<double>& x) {
  double v = 0;
  base::check(datamunge_algorithms_hill_wave_objective(x.data(), x.size(), &v));
  return v;
}
HillGrid hill_objective_grid(
    const HillObjective& f,
    double               lo,
    double               hi,
    double               step,
    std::size_t          max_points) {
  datamunge_algorithms_HillGrid g{};
  base::check(datamunge_algorithms_hill_objective_grid(f ? call_objective : nullptr, const_cast<HillObjective*>(&f),
                                                       lo, hi, step, max_points, &g));
  struct Owner {
    datamunge_algorithms_HillGrid* p;
    ~Owner() { datamunge_algorithms_HillGrid_free(p); }
  } owner{&g};
  HillGrid out;
  out.x.assign(g.x, g.x + g.count);
  out.values.assign(g.values, g.values + g.count);
  if (g.count)
    out.maximum = {{g.maximum_x}, g.maximum_value};
  return out;
}
} // namespace datamunge::algorithms
