/// @file stone_sip.cpp
/// @brief C++ wrapper over the C SIP factor/correction kernel (stone_sip.h).
#include <datamunge/algorithms/stone_sip.h>
#include <datamunge/algorithms/stone_sip.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy a C array into a vector.
std::vector<double> vec(const double* p, std::size_t n) {
  return std::vector<double>(p, p + n);
}
/// @brief Run the C kernel and convert the owned result.
StoneRun run(const StoneGrid& g, const StoneOptions& o, bool capture) {
  const datamunge_algorithms_StoneOptions opts{
      o.alpha, o.max_iterations, o.tolerance, o.max_cells, o.max_grid_visits, o.max_history_values};
  const datamunge_algorithms_StoneGridView view{
      g.nx,          g.ny,          g.Ap.data(), g.Ap.size(), g.Aw.data(), g.Aw.size(),
      g.Ae.data(),   g.Ae.size(),   g.As.data(), g.As.size(), g.An.data(), g.An.size(),
      g.b.data(),    g.b.size()};
  datamunge_algorithms_StoneRun c{};
  base::check(capture ? datamunge_algorithms_stone_sip_trace(&view, &opts, &c)
                      : datamunge_algorithms_stone_sip_run(&view, &opts, &c));
  struct Guard {
    datamunge_algorithms_StoneRun* p;
    ~Guard() { datamunge_algorithms_StoneRun_free(p); }
  } guard{&c};
  const auto n = c.n;
  StoneRun   r;
  r.result.x          = vec(c.x, n);
  r.result.iterations = c.iterations;
  r.result.residual   = c.residual;
  r.converged         = c.converged;
  r.initial_residual  = c.initial_residual;
  r.Lw                = vec(c.Lw, n);
  r.Ls                = vec(c.Ls, n);
  r.Lp                = vec(c.Lp, n);
  r.Ue                = vec(c.Ue, n);
  r.Un                = vec(c.Un, n);
  r.factorized_cells       = c.factorized_cells;
  r.residual_products      = c.residual_products;
  r.triangular_cells       = c.triangular_cells;
  r.correction_assignments = c.correction_assignments;
  r.factors.reserve(c.factor_count);
  for (std::size_t k = 0; k < c.factor_count; ++k) {
    const auto& f = c.factors[k];
    r.factors.push_back({f.index, f.west_denominator, f.south_denominator, f.first_fill, f.second_fill});
  }
  r.history.reserve(c.history_count);
  for (std::size_t k = 0; k < c.history_count; ++k) {
    const auto& h = c.history[k];
    r.history.push_back({h.iteration, h.residual, vec(h.x, n)});
  }
  return r;
}
} // namespace
StoneRun stone_sip_run(const StoneGrid& g, const StoneOptions& o) {
  return run(g, o, false);
}
StoneRun stone_sip_trace(const StoneGrid& g, const StoneOptions& o) {
  return run(g, o, true);
}
StoneResult stone_sip(
    int                        nx,
    int                        ny,
    const std::vector<double>& ap,
    const std::vector<double>& aw,
    const std::vector<double>& ae,
    const std::vector<double>& as,
    const std::vector<double>& an,
    const std::vector<double>& b,
    double                     alpha,
    int                        cap,
    double                     tol) {
  StoneOptions o;
  o.alpha          = alpha;
  o.max_iterations = cap;
  o.tolerance      = tol;
  return stone_sip_run({nx, ny, ap, aw, ae, as, an, b, {}}, o).result;
}
StoneGrid stone_poisson_example(int nx, int ny, std::uint32_t seed) {
  datamunge_algorithms_StoneGrid c{};
  base::check(datamunge_algorithms_stone_poisson_example(nx, ny, seed, &c));
  StoneGrid g;
  g.nx    = c.nx;
  g.ny    = c.ny;
  g.Ap    = vec(c.Ap, c.n);
  g.Aw    = vec(c.Aw, c.n);
  g.Ae    = vec(c.Ae, c.n);
  g.As    = vec(c.As, c.n);
  g.An    = vec(c.An, c.n);
  g.b     = vec(c.b, c.n);
  g.known = vec(c.known, c.n);
  datamunge_algorithms_StoneGrid_free(&c);
  return g;
}
} // namespace datamunge::algorithms
