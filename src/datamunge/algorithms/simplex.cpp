/// @file simplex.cpp
/// @brief C++ wrappers over the C bounded primal tableau producer (simplex.h).
#include <cmath>
#include <datamunge/algorithms/simplex.h>
#include <datamunge/algorithms/simplex.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Reproduce the validation order for ragged constraint rows (which the flat C API cannot express).
/// @param c Objective.
/// @param A Constraints.
/// @param b Right-hand sides.
/// @param o Policies.
/// @param bad First row whose length differs from c.
[[noreturn]] void ragged(
    const std::vector<double>&              c,
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SimplexOptions&                   o,
    std::size_t                             bad) {
  if (!std::isfinite(o.tolerance) || o.tolerance <= 0)
    throw std::invalid_argument("simplex: shape/tolerance");
  for (double x : c)
    if (!std::isfinite(x))
      throw std::invalid_argument("simplex: objective");
  for (std::size_t i = 0; i < bad; ++i) {
    if (!std::isfinite(b[i]) || b[i] < 0)
      throw std::invalid_argument("simplex: constraint shape/rhs");
    for (double x : A[i])
      if (!std::isfinite(x))
        throw std::invalid_argument("simplex: coefficient");
  }
  throw std::invalid_argument("simplex: constraint shape/rhs");
}
/// @brief Run the C producer and convert the owned result.
SimplexRun run(
    const std::vector<double>&              c,
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SimplexOptions&                   o,
    bool                                    capture) {
  const auto m = A.size(), n = c.size();
  if (b.size() != m)
    throw std::invalid_argument("simplex: shape/tolerance");
  std::vector<double> flat;
  for (std::size_t i = 0; i < m; ++i)
    if (A[i].size() != n)
      ragged(c, A, b, o, i);
  flat.reserve(m * n);
  for (const auto& row : A)
    flat.insert(flat.end(), row.begin(), row.end());
  datamunge_algorithms_SimplexRun r{};
  base::check(datamunge_algorithms_simplex_run(
      c.data(), n, flat.data(), b.data(), m, {o.tolerance, o.max_pivots, o.max_cells, o.max_history_values},
      capture ? 1 : 0, &r));
  struct Free {
    datamunge_algorithms_SimplexRun* p;
    ~Free() { datamunge_algorithms_SimplexRun_free(p); }
  } guard{&r};
  SimplexRun out;
  out.result.status = static_cast<SimplexStatus>(r.status);
  out.result.value  = r.value;
  out.result.x.assign(r.x, r.x + r.x_size);
  out.pivots       = r.pivots;
  out.cell_updates = r.cell_updates;
  const std::size_t cells = r.width * (r.rows + 1);
  out.history.reserve(r.history_size);
  for (std::size_t k = 0; k < r.history_size; ++k) {
    const auto&  h = r.history[k];
    SimplexPivot p{h.entering, h.leaving, h.row, h.pivot, {}, {}};
    if (r.rows)
      p.basis.assign(r.history_basis + k * r.rows, r.history_basis + (k + 1) * r.rows);
    const double* t = r.history_tableaux + k * cells;
    p.tableau.reserve(r.rows + 1);
    for (std::size_t i = 0; i <= r.rows; ++i)
      p.tableau.emplace_back(t + i * r.width, t + (i + 1) * r.width);
    out.history.push_back(std::move(p));
  }
  return out;
}
} // namespace
SimplexRun simplex_run(
    const std::vector<double>&              c,
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SimplexOptions&                   o) {
  return run(c, A, b, o, false);
}
SimplexRun simplex_trace(
    const std::vector<double>&              c,
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    const SimplexOptions&                   o) {
  return run(c, A, b, o, true);
}
SimplexResult simplex_maximize(
    const std::vector<double>&              c,
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b) {
  return simplex_run(c, A, b).result;
}
} // namespace datamunge::algorithms
