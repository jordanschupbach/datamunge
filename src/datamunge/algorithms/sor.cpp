/// @file sor.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/sor.h).
#include <datamunge/algorithms/sor.h>
#include <datamunge/algorithms/sor.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
/// @brief Private invocation-local wrapper helpers.
namespace {
/// @brief Runs the C producer and converts (and releases) its result.
/// @param A Complete matrix.
/// @param b Complete RHS.
/// @param o Controls/policies.
/// @param capture Retain sweeps.
/// @return Actual result.
SORRun run(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SOROptions&                       o,
    bool                                    capture) {
  std::vector<const double*> rows;
  std::vector<std::size_t>   widths;
  rows.reserve(A.size());
  widths.reserve(A.size());
  for (const auto& row : A) {
    rows.push_back(row.data());
    widths.push_back(row.size());
  }
  const datamunge_algorithms_SOROptions c_options{
      o.omega, o.max_iterations, o.tolerance, o.max_cells, o.max_coefficient_visits, o.max_history_values};
  struct Owner {
    datamunge_algorithms_SORRun c{};
    ~Owner() { datamunge_algorithms_SORRun_free(&c); }
  } owner;
  base::check(datamunge_algorithms_sor_run(
      rows.data(), widths.data(), A.size(), b.data(), b.size(), &c_options, capture, &owner.c));
  const auto& c = owner.c;
  SORRun      r;
  r.solution.converged  = c.converged;
  r.solution.x.assign(c.x, c.x + c.n);
  r.solution.iterations = c.iterations;
  r.solution.residual   = c.residual;
  r.initial_residual    = c.initial_residual;
  r.coordinate_updates  = c.coordinate_updates;
  r.off_diagonal_visits = c.off_diagonal_visits;
  r.residual_products   = c.residual_products;
  r.sweeps.reserve(c.sweep_count);
  for (std::size_t k = 0; k < c.sweep_count; ++k)
    r.sweeps.push_back(
        {c.sweep_iterations[k],
         std::vector<double>(c.sweep_x + k * c.n, c.sweep_x + (k + 1) * c.n),
         c.sweep_residuals[k]});
  return r;
}
} // namespace
SORRun sor_run(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SOROptions&                       o) {
  return run(A, b, o, false);
}
SORRun sor_trace(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SOROptions&                       o) {
  return run(A, b, o, true);
}
IterativeSolution sor(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    double                                  omega,
    int                                     cap,
    double                                  tol) {
  SOROptions o;
  o.omega          = omega;
  o.max_iterations = cap;
  o.tolerance      = tol;
  return sor_run(A, b, o).solution;
}
} // namespace datamunge::algorithms
