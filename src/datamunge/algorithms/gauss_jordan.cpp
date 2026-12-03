/// @file gauss_jordan.cpp
/// @brief Gauss-Jordan reduction, snapshots and inverse residuals (wrapper over
///        datamunge/algorithms/gauss_jordan.h).
#include <datamunge/algorithms/gauss_jordan.h>
#include <datamunge/algorithms/gauss_jordan.hpp>
#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::algorithms {
namespace {
/// @brief Borrowed row pointers and widths of a nested matrix.
struct Rows {
  std::vector<const double*> rows;
  std::vector<std::size_t>   widths;
  explicit Rows(const GaussianMatrix& m) {
    rows.reserve(m.size());
    widths.reserve(m.size());
    for (const auto& r : m) {
      rows.push_back(r.data());
      widths.push_back(r.size());
    }
  }
};
/// @brief Nested copy of a row-major n x n block.
template <class T>
std::vector<std::vector<T>> nested(const T* data, std::size_t n) {
  std::vector<std::vector<T>> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.emplace_back(data + i * n, data + (i + 1) * n);
  return out;
}
/// @brief Owned C++ copy of a C run.
GaussJordanRun convert(const datamunge_algorithms_GaussJordanRun& c) {
  const std::size_t n = c.n;
  GaussJordanRun    out;
  out.result.solved = c.solved;
  if (c.solved && n) {
    out.result.x.assign(c.x, c.x + n);
    out.result.inverse = nested(c.inverse, n);
  }
  if (n) {
    out.reduced = nested(c.reduced, n);
    out.rhs.assign(c.rhs, c.rhs + n);
    out.row_order.assign(c.row_order, c.row_order + n);
  }
  const auto& w             = c.work;
  out.work                  = {w.identity_diagonal_writes, w.pivot_comparisons, w.row_swaps,
                               w.normalizations,           w.eliminations,      w.a_divisions,
                               w.transform_divisions,      w.rhs_divisions,     w.a_updates,
                               w.transform_updates,        w.rhs_updates};
  out.accepted_pivots       = c.accepted_pivots;
  out.cutoff                = c.cutoff;
  out.max_clear_factor      = c.max_clear_factor;
  return out;
}
/// @brief Runs the C solver.
GaussJordanRun solve(const GaussianMatrix& a, const std::vector<double>& b, double cutoff) {
  const Rows                          r(a);
  datamunge_algorithms_GaussJordanRun c{};
  base::check(datamunge_algorithms_gauss_jordan_solve(r.rows.data(), r.widths.data(), a.size(), b.data(), b.size(),
                                                      cutoff, &c));
  base::Handle<datamunge_algorithms_GaussJordanRun, datamunge_algorithms_GaussJordanRun_free> owned(&c);
  return convert(c);
}
} // namespace

/// @copydoc gauss_jordan_trace_entries()
std::size_t gauss_jordan_trace_entries(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_gauss_jordan_trace_entries(n, &out));
  return out;
}
/// @copydoc gauss_jordan_solve()
GaussJordanRun
gauss_jordan_solve(const GaussianMatrix& a, const std::vector<double>& b, double cutoff) {
  return solve(a, b, cutoff);
}
/// @copydoc gauss_jordan_trace()
GaussJordanTrace gauss_jordan_trace(
    const GaussianMatrix&      a,
    const std::vector<double>& b,
    std::size_t                max_entries,
    double                     cutoff) {
  const Rows                            r(a);
  datamunge_algorithms_GaussJordanTrace c{};
  base::check(datamunge_algorithms_gauss_jordan_trace(r.rows.data(), r.widths.data(), a.size(), b.data(), b.size(),
                                                      max_entries, cutoff, &c));
  base::Handle<datamunge_algorithms_GaussJordanTrace, datamunge_algorithms_GaussJordanTrace_free> owned(&c);
  const std::size_t n = c.n;
  GaussJordanTrace  out;
  if (n) {
    out.input = nested(c.input, n);
    out.rhs.assign(c.rhs, c.rhs + n);
  }
  out.run = convert(c.run);
  out.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto&      e = c.events[i];
    GaussJordanEvent ev;
    ev.kind   = e.kind;
    ev.column = e.column;
    ev.row    = e.row;
    ev.value  = e.value;
    if (n) {
      ev.matrix    = nested(e.matrix, n);
      ev.transform = nested(e.transform, n);
      ev.rhs.assign(e.rhs, e.rhs + n);
      ev.row_order.assign(e.row_order, e.row_order + n);
    }
    out.events.push_back(std::move(ev));
  }
  out.captured_entries = c.captured_entries;
  return out;
}
/// @copydoc gauss_jordan()
GaussJordanResult gauss_jordan(std::vector<std::vector<double>> a, std::vector<double> b) {
  return solve(a, b, 1e-12).result;
}
/// @copydoc inverse_residual_summary()
InverseResidualSummary inverse_residual_summary(
    const GaussianMatrix& a,
    const GaussianMatrix& candidate,
    std::size_t           max_entries) {
  const Rows                                  ra(a), rv(candidate);
  datamunge_algorithms_InverseResidualSummary c{};
  base::check(datamunge_algorithms_inverse_residual_summary(ra.rows.data(), ra.widths.data(), a.size(),
                                                            rv.rows.data(), rv.widths.data(), candidate.size(),
                                                            max_entries, &c));
  base::Handle<datamunge_algorithms_InverseResidualSummary, datamunge_algorithms_InverseResidualSummary_free> owned(&c);
  InverseResidualSummary out;
  if (c.n) {
    out.left_product  = nested(c.left_product, c.n);
    out.right_product = nested(c.right_product, c.n);
  }
  out.left_error_inf  = c.left_error_inf;
  out.right_error_inf = c.right_error_inf;
  out.a_inf           = c.a_inf;
  out.candidate_inf   = c.candidate_inf;
  out.norm_product    = c.norm_product;
  return out;
}
} // namespace datamunge::algorithms
