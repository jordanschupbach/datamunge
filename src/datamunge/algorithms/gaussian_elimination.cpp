/// @file gaussian_elimination.cpp
/// @brief C++ wrappers over the C Gaussian elimination API (gaussian_elimination.h).
#include <datamunge/algorithms/gaussian_elimination.h>
#include <datamunge/algorithms/gaussian_elimination.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of a nested matrix.
struct Rows {
  std::vector<const double*> rows;
  std::vector<std::size_t>   widths;
  explicit Rows(const GaussianMatrix& a) {
    rows.reserve(a.size());
    widths.reserve(a.size());
    for (const auto& r : a) {
      rows.push_back(r.data());
      widths.push_back(r.size());
    }
  }
};
/// @brief Nested matrix from an n x n row-major array.
GaussianMatrix matrix(const double* a, std::size_t n) {
  GaussianMatrix m(n);
  for (std::size_t i = 0; i < n; ++i) m[i].assign(a + i * n, a + (i + 1) * n);
  return m;
}
/// @brief C++ run from the C record.
GaussianEliminationRun from_c(const datamunge_algorithms_GaussianEliminationRun& c) {
  GaussianEliminationRun r;
  r.solution.solved = c.solved;
  if (c.solved) r.solution.x.assign(c.x, c.x + c.n);
  r.upper = matrix(c.upper, c.n);
  r.rhs.assign(c.rhs, c.rhs + c.n);
  r.row_order.assign(c.row_order, c.row_order + c.n);
  const auto& w = c.work;
  r.work = {w.pivot_comparisons, w.row_swaps,     w.eliminations,  w.coefficient_updates,
            w.rhs_updates,       w.back_products, w.back_divisions};
  r.accepted_pivots = c.accepted_pivots;
  r.cutoff          = c.cutoff;
  r.initial_max     = c.initial_max;
  r.max_coefficient = c.max_coefficient;
  r.max_multiplier  = c.max_multiplier;
  r.growth          = c.growth;
  return r;
}
} // namespace

std::size_t gaussian_elimination_trace_entries(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_gaussian_elimination_trace_entries(n, &out));
  return out;
}

GaussianEliminationRun gaussian_elimination_solve(const GaussianMatrix& a, const std::vector<double>& b,
                                                  double cutoff) {
  const Rows r(a);
  datamunge_algorithms_GaussianEliminationRun c{};
  base::check(datamunge_algorithms_gaussian_elimination_solve(r.rows.data(), r.widths.data(), a.size(), b.data(),
                                                              b.size(), cutoff, &c));
  struct Release {
    datamunge_algorithms_GaussianEliminationRun* c;
    ~Release() { datamunge_algorithms_GaussianEliminationRun_free(c); }
  } release{&c};
  return from_c(c);
}

GaussianEliminationTrace gaussian_elimination_trace(const GaussianMatrix& a, const std::vector<double>& b,
                                                    std::size_t max_entries, double cutoff) {
  const Rows r(a);
  datamunge_algorithms_GaussianEliminationTrace c{};
  base::check(datamunge_algorithms_gaussian_elimination_trace(r.rows.data(), r.widths.data(), a.size(), b.data(),
                                                              b.size(), max_entries, cutoff, &c));
  struct Release {
    datamunge_algorithms_GaussianEliminationTrace* c;
    ~Release() { datamunge_algorithms_GaussianEliminationTrace_free(c); }
  } release{&c};
  GaussianEliminationTrace t;
  t.input = matrix(c.input, c.n);
  t.rhs.assign(c.rhs, c.rhs + c.n);
  t.run = from_c(c.run);
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({e.kind, e.column, e.row, e.value, matrix(e.matrix, c.n),
                        std::vector<double>(e.rhs, e.rhs + c.n), std::vector<double>(e.x, e.x + e.x_size),
                        std::vector<std::size_t>(e.row_order, e.row_order + c.n)});
  }
  t.captured_entries = c.captured_entries;
  return t;
}

LinearSolution gaussian_elimination(std::vector<std::vector<double>> a, std::vector<double> b) {
  const Rows r(a);
  LinearSolution out;
  std::vector<double> x(a.size());
  bool solved = false;
  base::check(datamunge_algorithms_gaussian_elimination(r.rows.data(), r.widths.data(), a.size(), b.data(), b.size(),
                                                        &solved, x.data()));
  out.solved = solved;
  if (solved) out.x = std::move(x);
  return out;
}

GaussianSystem gaussian_elimination_example() {
  double a[9], b[3];
  datamunge_algorithms_gaussian_elimination_example(a, b);
  return {matrix(a, 3), std::vector<double>(b, b + 3)};
}

GaussianMatrix gaussian_elimination_growth_matrix(std::size_t n, std::size_t max_entries) {
  double* a = nullptr;
  base::check(datamunge_algorithms_gaussian_elimination_growth_matrix(n, max_entries, &a));
  base::CBuffer<double> owned(a);
  return matrix(a, n);
}

GaussianResidualSummary gaussian_residual_summary(const GaussianMatrix& a, const std::vector<double>& b,
                                                  const std::vector<double>& x) {
  const Rows r(a);
  datamunge_algorithms_GaussianResidualSummary c{};
  base::check(datamunge_algorithms_gaussian_residual_summary(r.rows.data(), r.widths.data(), a.size(), b.data(),
                                                             b.size(), x.data(), x.size(), &c));
  base::CBuffer<long double> owned(c.residual);
  GaussianResidualSummary s;
  s.residual.assign(c.residual, c.residual + c.n);
  s.residual_inf   = c.residual_inf;
  s.matrix_inf     = c.matrix_inf;
  s.x_inf          = c.x_inf;
  s.b_inf          = c.b_inf;
  s.backward_error = c.backward_error;
  return s;
}
} // namespace datamunge::algorithms
