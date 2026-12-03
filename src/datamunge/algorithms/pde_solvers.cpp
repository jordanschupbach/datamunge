/// @file pde_solvers.cpp
/// @brief C++ wrappers over the C uniform Poisson solver (pde_solvers.h).
#include <datamunge/algorithms/pde_solvers.h>
#include <datamunge/algorithms/pde_solvers.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Calls the C++ source; exceptions are carried across the C layer.
datamunge_status source(void* user, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(user))(x); });
}
/// @brief Runs the C solver, returning the owned C result.
datamunge_algorithms_PoissonResult run(
    const std::function<double(double)>& f, double alpha, double beta, int n, bool diagnostics) {
  datamunge_algorithms_PoissonResult c{};
  base::check(datamunge_algorithms_finite_difference_poisson(
      f ? source : nullptr, const_cast<std::function<double(double)>*>(&f), alpha, beta, n, diagnostics, &c));
  return c;
}
} // namespace

std::vector<double> finite_difference_poisson(
    const std::function<double(double)>& f, double alpha, double beta, int n) {
  auto c = run(f, alpha, beta, n, false);
  base::Handle<datamunge_algorithms_PoissonResult, datamunge_algorithms_PoissonResult_free> owned(&c);
  return std::vector<double>(c.u, c.u + c.n + 2);
}

FiniteDifferencePoissonResult finite_difference_poisson_solve(
    const std::function<double(double)>& f, double alpha, double beta, int n) {
  auto c = run(f, alpha, beta, n, true);
  base::Handle<datamunge_algorithms_PoissonResult, datamunge_algorithms_PoissonResult_free> owned(&c);
  FiniteDifferencePoissonResult r;
  r.h            = c.h;
  r.diagonal     = c.diagonal;
  r.off_diagonal = c.off_diagonal;
  r.x.assign(c.x, c.x + c.n + 2);
  r.source.assign(c.source, c.source + c.n);
  r.rhs.assign(c.rhs, c.rhs + c.n);
  r.u.assign(c.u, c.u + c.n + 2);
  r.residual.assign(c.residual, c.residual + c.n);
  r.max_abs_residual = c.max_abs_residual;
  return r;
}

} // namespace datamunge::algorithms
