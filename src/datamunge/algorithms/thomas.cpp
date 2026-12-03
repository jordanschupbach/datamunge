/// @file thomas.cpp
/// @brief C++ wrapper over the C tridiagonal sweeps (thomas.h).
#include <datamunge/algorithms/thomas.h>
#include <datamunge/algorithms/thomas.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Check the four lengths (the C API takes one n), run the C kernel and convert.
ThomasRun execute(
    const std::vector<double>& sub,
    const std::vector<double>& diag,
    const std::vector<double>& super,
    const std::vector<double>& rhs,
    const ThomasOptions&       o,
    bool                       capture) {
  const auto n = diag.size();
  if (sub.size() != n || super.size() != n || rhs.size() != n)
    throw std::invalid_argument("Thomas vector geometry");
  const datamunge_algorithms_ThomasOptions co{o.max_rows, o.max_records};
  datamunge_algorithms_ThomasRun           c{};
  base::check(capture ? datamunge_algorithms_thomas_trace(sub.data(), diag.data(), super.data(), rhs.data(), n, &co, &c)
                      : datamunge_algorithms_thomas_run(sub.data(), diag.data(), super.data(), rhs.data(), n, &co, &c));
  struct Guard {
    datamunge_algorithms_ThomasRun* p;
    ~Guard() { datamunge_algorithms_ThomasRun_free(p); }
  } guard{&c};
  ThomasRun r;
  r.x.assign(c.x, c.x + c.n);
  r.diagonal.assign(c.diagonal, c.diagonal + c.n);
  r.rhs.assign(c.rhs, c.rhs + c.n);
  r.residual.assign(c.residual, c.residual + c.n);
  r.residual_norm = c.residual_norm;
  r.eliminations  = c.eliminations;
  r.substitutions = c.substitutions;
  r.divisions     = c.divisions;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.backward, s.row, s.multiplier, s.pivot, s.rhs, s.value});
  }
  return r;
}
} // namespace
ThomasRun thomas_run(
    const std::vector<double>& sub,
    const std::vector<double>& diag,
    const std::vector<double>& super,
    const std::vector<double>& rhs,
    const ThomasOptions&       options) {
  return execute(sub, diag, super, rhs, options, false);
}
ThomasRun thomas_trace(
    const std::vector<double>& sub,
    const std::vector<double>& diag,
    const std::vector<double>& super,
    const std::vector<double>& rhs,
    const ThomasOptions&       options) {
  return execute(sub, diag, super, rhs, options, true);
}
std::vector<double> thomas_solve(
    std::vector<double> sub,
    std::vector<double> diag,
    std::vector<double> super,
    std::vector<double> rhs) {
  return thomas_run(sub, diag, super, rhs).x;
}
ThomasGrid thomas_poisson_example(std::size_t n) {
  datamunge_algorithms_ThomasGrid c{};
  base::check(datamunge_algorithms_thomas_poisson_example(n, &c));
  struct Guard {
    datamunge_algorithms_ThomasGrid* p;
    ~Guard() { datamunge_algorithms_ThomasGrid_free(p); }
  } guard{&c};
  ThomasGrid g;
  g.sub.assign(c.sub, c.sub + c.n);
  g.diagonal.assign(c.diagonal, c.diagonal + c.n);
  g.super.assign(c.super, c.super + c.n);
  g.rhs.assign(c.rhs, c.rhs + c.n);
  g.coordinates.assign(c.coordinates, c.coordinates + c.n);
  g.exact.assign(c.exact, c.exact + c.n);
  return g;
}
} // namespace datamunge::algorithms
